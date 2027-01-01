import ArgumentParser
import Foundation
import Hummingbird
import Logging
import MLX
import BamyanggangCore
import BamyanggangServer

@main
struct Bamyanggang: AsyncParsableCommand {
  static let configuration = CommandConfiguration(
    abstract: "Off-board big model inference for openpilot (GPU on LAN), on Apple Silicon.",
    subcommands: [Serve.self, Quantize.self, Bench.self, Profile.self, Soak.self, NeuralBench.self, Verify.self, Import.self],
    defaultSubcommand: Serve.self
  )
}

struct Serve: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Run the KServe v2 inference server.")

  @Option(help: "Address to bind.") var host = "0.0.0.0"
  @Option(help: "Port (KServe/Triton HTTP default is 8000).") var port = 8000
  @Option(help: "Model directory: graph.json + weights.safetensors (tools/onnx2mlx.py), or + neural.mlmodelc (tools/coreml/convert.py).")
  var model = "Models/big_driving"

  func run() async throws {
    // Keep fp32 layers at full 23-bit precision on NAX GPUs (fp16 layers still use NAX).
    setenv("MLX_ENABLE_TF32", "0", 0)
    var logger = Logger(label: "bamyanggang")
    logger.logLevel = .info
    let engine = try Engine(modelDirectory: URL(fileURLWithPath: model))
    let status = await engine.snapshot()
    logger.info("model \(status.modelCheckpoint), device=\(Device.defaultDevice()); compiling…")
    let server = Task.detached(priority: .high) { [host, port, logger] in
      try await Server.run(engine: engine, host: host, port: port, logger: logger) {
        logger.info("listening on \(host):\(port)")
      }
    }
    try await withTaskCancellationHandler {
      try await server.value
    } onCancel: {
      server.cancel()
    }
  }
}

struct Quantize: ParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Write an 8-bit copy of a model directory.")

  @Argument(help: "Model directory from tools/onnx2mlx.py.") var model: String
  @Argument(help: "Directory to create.") var output: String

  func run() throws {
    let target = URL(fileURLWithPath: output)
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: false)
    try Quantization.quantize(URL(fileURLWithPath: model), to: target)
  }
}

/// Bandwidth-bound proxy for the big model: streams ~N params of fp16 weights per step,
/// which is the floor on latency regardless of backend. Answers "can this Mac do 20Hz?".
struct Bench: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Synthetic weight-streaming benchmark (no real model).")

  @Option(help: "Total parameters in millions (big model ≈ 877).") var paramsM = 877.0
  @Option(help: "Hidden size of each synthetic layer.") var dim = 2048
  @Option(help: "Tokens per step.") var tokens = 64
  @Option var iters = 200

  func run() async throws {
    let layers = max(1, Int(paramsM * 1e6) / (dim * dim))
    let bytes = layers * dim * dim * 2
    print("device=\(Device.defaultDevice()) layers=\(layers)x\(dim)x\(dim) fp16 ≈ \(bytes / 1_000_000) MB/step, tokens=\(tokens)")
    let weights = (0..<layers).map { _ in MLXRandom.normal([dim, dim], dtype: .float16) * (1 / Float(dim).squareRoot()) }
    eval(weights)

    let x = MLXRandom.normal([tokens, dim], dtype: .float16)
    let step = { weights.reduce(x) { h, w in matmul(h, w) } }
    for _ in 0..<10 { eval(step()) }

    var samples: [Double] = []
    for _ in 0..<iters {
      let t0 = DispatchTime.now().uptimeNanoseconds
      eval(step())
      samples.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
    }
    samples.sort()
    let p = { (q: Double) in samples[min(samples.count - 1, Int(Double(samples.count) * q))] }
    print(String(format: "step ms p50=%.2f p90=%.2f p99=%.2f max=%.2f", p(0.5), p(0.9), p(0.99), samples.last!))
    print(String(format: "effective weight bandwidth ≈ %.0f GB/s, 20Hz budget used ≈ %.0f%%",
                 Double(bytes) / (p(0.5) / 1000) / 1e9, p(0.5) / 50 * 100))
  }
}

/// Where a step's time goes: the compiled step, then op by op (uncompiled), summed per op type.
struct Profile: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Time the model step and its ops on zero inputs.")

  @Option(help: "Model directory from tools/onnx2mlx.py.") var model = "Models/big_driving"
  @Option(help: "Compiled steps to time.") var steps = 100
  @Option(help: "Slowest nodes to list.") var top = 15

  func run() async throws {
    setenv("MLX_ENABLE_TF32", "0", 0)
    let directory = URL(fileURLWithPath: model)
    let compiled = try DrivingModel(directory: directory)
    guard compiled.neural == nil else { throw ValidationError("profile is for models that run through MLX, see neural-bench") }
    let frame = Dictionary(uniqueKeysWithValues: compiled.inputs.map {
      ($0.name, MLXArray.zeros($0.shape, dtype: DrivingModel.dtype($0.dtype)))
    })
    var state = compiled.initialState()
    var samples: [Double] = []
    for i in 0..<(steps + 10) {
      let t0 = DispatchTime.now().uptimeNanoseconds
      let (out, next) = compiled.step(frame, state: state)
      eval([out] + next)
      state = next
      if i >= 10 { samples.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6) }
    }
    samples.sort()
    print(String(format: "compiled step ms: p10 %.2f  p50 %.2f  p90 %.2f", samples[samples.count / 10], samples[samples.count / 2],
                 samples[samples.count * 9 / 10]))

    let plain = try DrivingModel(directory: directory, compile: false)
    let feeds = Dictionary(uniqueKeysWithValues: zip(plain.inputs.map(\.name) + plain.states.map(\.name),
                                                     plain.inputs.map { frame[$0.name]! } + plain.initialState()))
    var kinds: [String: Int] = [:]
    var mm: [String: (n: Int, gflop: Double)] = [:]
    for r in try plain.graph.dtypes(feeds) {
      if ["MatMul", "Gemm", "Conv", "LayerNormalization", "Softmax"].contains(r.op) { kinds["\(r.op) \(r.dtype)", default: 0] += 1 }
      if ["MatMul", "Gemm"].contains(r.op), r.shapes.count >= 3 {
        let a = r.shapes[0], out = r.shapes.last!
        let flop = 2.0 * Double(out.reduce(1, *)) * Double(a.last!)
        mm["\(r.op) \(r.shapes[0]) x \(r.shapes[1])", default: (0, 0)].n += 1
        mm["\(r.op) \(r.shapes[0]) x \(r.shapes[1])", default: (0, 0)].gflop += flop / 1e9
      }
      if r.op == "Conv", r.shapes.count >= 3 {
        let w = r.shapes[1], out = r.shapes.last!  // w is (O, kH, kW, I/g) after prepareConvWeights
        let flop = 2.0 * Double(out.reduce(1, *)) * Double(w[1] * w[2] * w[3])
        mm["Conv \(r.shapes[0]) w\(w)", default: (0, 0)].n += 1
        mm["Conv \(r.shapes[0]) w\(w)", default: (0, 0)].gflop += flop / 1e9
      }
    }
    print("output dtypes:", kinds.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " "))
    print(String(format: "matmul+conv GFLOP per step: %.1f", mm.values.reduce(0) { $0 + $1.gflop }))
    for (k, v) in mm.sorted(by: { $0.value.gflop > $1.value.gflop }).prefix(15) {
      print(String(format: "  %6.2f GFLOP  x%-3d %@", v.gflop, v.n, k as NSString))
    }
    let rows = try plain.graph.profile(feeds)
    var byOp: [String: (n: Int, ms: Double)] = [:]
    for r in rows { byOp[r.op, default: (0, 0)].n += 1; byOp[r.op, default: (0, 0)].ms += r.ms }
    print(String(format: "op by op (uncompiled, each op evaluated alone): total %.2f ms", rows.reduce(0) { $0 + $1.ms }))
    for (op, v) in byOp.sorted(by: { $0.value.ms > $1.value.ms }) {
      print(String(format: "  %-20@ %4d nodes  %7.2f ms", op as NSString, v.n, v.ms))
    }
    print("slowest nodes:")
    for r in rows.prefix(top) { print(String(format: "  %-40@ %-18@ %6.2f ms", r.name as NSString, r.op as NSString, r.ms)) }
  }
}

/// Runs the model like a drive does (one frame every 50ms) and reports temperatures, step times
/// and thermal pressure as they go, to see when and how hard this Mac throttles.
struct Soak: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Sustained 20Hz model load, reporting temperature and throttling.")

  @Option(help: "Model directory from tools/onnx2mlx.py.") var model = "Models/big_driving"
  @Option(help: "Minutes to run.") var minutes = 20.0
  @Option(help: "Frames per second (the comma sends 20).") var hz = 20.0
  @Option(help: "Seconds between report lines.") var every = 30.0

  func run() async throws {
    setenv("MLX_ENABLE_TF32", "0", 0)
    let driving = try DrivingModel(directory: URL(fileURLWithPath: model))
    let session = Session(model: driving)
    let frame = Dictionary(uniqueKeysWithValues: driving.inputs.map { ($0.name, Data(count: $0.shape.reduce(1, *) * DrivingModel.dtype($0.dtype).size)) })
    let sensors = ThermalSensors()
    let period = UInt64(1e9 / hz)
    let start = DispatchTime.now().uptimeNanoseconds
    let end = start + UInt64(minutes * 60e9)
    var next = start, nextReport = start, nextRead = start
    var steps: [Double] = []
    var late = 0
    var pressure = sensors.read().pressure
    func elapsed(_ t: UInt64) -> String { String(format: "%5.1fm", Double(t - start) / 60e9) }
    func celsius(_ v: Double?) -> String { v.map { String(format: "%5.1f", $0) } ?? "    —" }
    print("  time  steps  p50 ms  p90 ms  max ms  late   soc °C  max °C  batt °C  pressure")
    while true {
      let now = DispatchTime.now().uptimeNanoseconds
      guard now < end else { break }
      if now < next { try await Task.sleep(nanoseconds: next - now) }
      next += period
      let t0 = DispatchTime.now().uptimeNanoseconds
      if t0 > next { late += 1; next = t0 }  // can't keep up: don't queue a burst behind it
      _ = try session.step(frame, seq: nil, start: false)
      let t1 = DispatchTime.now().uptimeNanoseconds
      steps.append(Double(t1 - t0) / 1e6)
      if t1 >= nextRead {
        nextRead += 1_000_000_000
        let r = sensors.read()
        if r.pressure != pressure {
          print("\(elapsed(t1))  thermal pressure \(pressure.rawValue) → \(r.pressure.rawValue) at SoC max \(celsius(r.socMaxTempC)) °C")
          pressure = r.pressure
        }
        if t1 >= nextReport, !steps.isEmpty {
          nextReport += UInt64(every * 1e9)
          let sorted = steps.sorted()
          print(String(format: "%@  %5d  %6.2f  %6.2f  %6.2f  %4d   %@   %@    %@  %@", elapsed(t1), steps.count,
                       sorted[sorted.count / 2], sorted[sorted.count * 9 / 10], sorted.last!, late,
                       celsius(r.socTempC), celsius(r.socMaxTempC), celsius(r.batteryTempC), r.pressure.rawValue))
          fflush(stdout)
          steps.removeAll(keepingCapacity: true)
          late = 0
        }
      }
    }
  }
}

/// A model sunnypilot publishes only compiled, from the model of the same architecture comma published as ONNX
/// (tools/pkl2weights.py --reference-artifact, as the app does it), checked against the artifact's own step.
struct Import: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Convert a compiled sunnypilot model (.pkl) by its reference model.")

  @Argument(help: "The compiled model (.pkl).") var artifact: String
  @Option(help: "The reference model, converted (graph.json, weights.safetensors).") var reference: String
  @Option(help: "The reference model's own compiled artifact (.pkl).") var referenceArtifact: String
  @Option(help: "Take a part out of the reference's graph: OLD=NEW uses tensor NEW wherever OLD was used.") var bypass: [String] = []
  @Option(help: "Display name.") var name: String
  @Option(help: "Output folder (must not exist).") var out: String

  func run() async throws {
    setenv("MLX_ENABLE_TF32", "0", 0)
    let place = URL(fileURLWithPath: out)
    try FileManager.default.createDirectory(at: place, withIntermediateDirectories: false)
    let swaps = Dictionary(uniqueKeysWithValues: bypass.map { b in
      let parts = b.split(separator: "=", maxSplits: 1).map(String.init)
      return (parts[0], parts.count > 1 ? parts[1] : "")
    })
    let start = Date()
    try ArtifactConverter.convert(URL(fileURLWithPath: artifact), reference: URL(fileURLWithPath: reference),
                                  referenceArtifact: URL(fileURLWithPath: referenceArtifact), bypass: swaps, to: place, name: name)
    print(String(format: "converted in %.1f s", Date().timeIntervalSince(start)))
    let off = try ArtifactConverter.check(place, against: URL(fileURLWithPath: artifact))
    print(off.isEmpty ? "every output slice follows the artifact's check" : "off: \(off.joined(separator: ", "))")
    if !off.isEmpty { throw ExitCode.failure }
  }
}

/// Checks a converted model against its reference.safetensors (tools/make_reference.py, or the
/// compiled artifact's own check from tools/pkl2weights.py) output by output, so a wrong part of
/// the model shows up by name. A step's reference state is used when the reference has one.
struct Verify: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Compare a model with its reference outputs, per output slice.")

  @Option(help: "Model directory (graph.json, weights.safetensors, reference.safetensors).") var model = "Models/big_driving"
  @Option(help: "Also print every value of these output slices, model vs reference.") var show: [String] = []
  @Option(help: "Write the step's outputs, model and reference, to this .npy-free raw float32 file pair (prefix).") var dump: String?

  func run() async throws {
    let directory = URL(fileURLWithPath: model)
    let ref = try loadArrays(url: directory.appending(path: "reference.safetensors"))
    let driving = try DrivingModel(directory: directory)
    let steps = Set(ref.keys.compactMap { Int($0.split(separator: ".")[0]) }).count
    var state = driving.initialState()
    let slices = driving.metadata.outputSlices.compactMap { name, b -> (String, Int, Int)? in
      guard b.count >= 2, let lo = b[0], let hi = b[1] else { return nil }
      return (name, lo, hi)
    }.sorted { $0.1 < $1.1 }
    for step in 0..<steps {
      if driving.states.allSatisfy({ ref["\(step).in.\($0.name)"] != nil }) {
        state = driving.states.map { ref["\(step).in.\($0.name)"]! }
      }
      let frame = Dictionary(uniqueKeysWithValues: driving.inputs.map { ($0.name, ref["\(step).in.\($0.name)"]!) })
      let (out, next) = driving.step(frame, state: state)
      eval([out] + next)
      let got = out.asType(.float32).reshaped([-1]).asArray(Float.self)
      let want = ref["\(step).out.outputs"]!.asType(.float32).reshaped([-1]).asArray(Float.self)
      try validate(got, against: want, step: step, name: "outputs")
      if let dump {
        try got.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(dump).model.f32")) }
        try want.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(dump).ref.f32")) }
      }
      print("step \(step)        slice  corr     relErr   (meanAbs / mean|ref|)")
      for (name, lo, hi) in slices where hi <= got.count && hi > lo {
        let (c, r) = compare(Array(got[lo..<hi]), Array(want[lo..<hi]))
        print(String(format: "  %-24@ %7.4f  %7.4f%@", name as NSString, c, r, r > 0.05 ? "  <-- off" : ""))
        if show.contains(name) {
          print("    model:     " + got[lo..<hi].prefix(16).map { String(format: "%.4f", $0) }.joined(separator: " "))
          print("    reference: " + want[lo..<hi].prefix(16).map { String(format: "%.4f", $0) }.joined(separator: " "))
          let errs = zip(got[lo..<hi], want[lo..<hi]).map { abs(Double($0) - Double($1)) }.sorted()
          let scale = want[lo..<hi].map { abs(Double($0)) }.reduce(0, +) / Double(hi - lo)
          print(String(format: "    |err| / mean|ref|: median %.4f  p90 %.4f  p99 %.4f  max %.4f", errs[errs.count / 2] / scale,
                       errs[errs.count * 9 / 10] / scale, errs[errs.count * 99 / 100] / scale, errs.last! / scale))
        }
      }
      for (spec, value) in zip(driving.states, next) {
        guard let w = ref["\(step).out.next_\(spec.name)"] else { continue }
        let actual = value.asType(.float32).reshaped([-1]).asArray(Float.self)
        let expected = w.asType(.float32).reshaped([-1]).asArray(Float.self)
        try validate(actual, against: expected, step: step, name: "next_\(spec.name)")
        let (c, r) = compare(actual, expected)
        print(String(format: "  next_%-19@ %7.4f  %7.4f%@", spec.name as NSString, c, r, r > 0.05 ? "  <-- off" : ""))
      }
      state = next
    }
  }

  private func validate(_ actual: [Float], against expected: [Float], step: Int, name: String) throws {
    guard !actual.isEmpty, actual.count == expected.count else {
      throw ValidationError("Step \(step) has incompatible \(name) sizes.")
    }
    guard actual.allSatisfy(\.isFinite), expected.allSatisfy(\.isFinite) else {
      throw ValidationError("Step \(step) has a non-finite value in \(name) or its reference.")
    }
  }

  private func compare(_ a: [Float], _ b: [Float]) -> (corr: Double, relErr: Double) {
    let n = Double(a.count)
    let ma = a.reduce(0.0) { $0 + Double($1) } / n, mb = b.reduce(0.0) { $0 + Double($1) } / n
    var cov = 0.0, va = 0.0, vb = 0.0, err = 0.0, scale = 0.0
    for (x, y) in zip(a, b) {
      let dx = Double(x) - ma, dy = Double(y) - mb
      cov += dx * dy; va += dx * dx; vb += dy * dy
      err += abs(Double(x) - Double(y)); scale += abs(Double(y))
    }
    return (va > 0 && vb > 0 ? cov / (va * vb).squareRoot() : (err == 0 ? 1 : 0), scale > 0 ? err / scale : err)
  }
}
