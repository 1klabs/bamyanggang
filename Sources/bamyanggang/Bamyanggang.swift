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
    subcommands: [Serve.self, Bench.self],
    defaultSubcommand: Serve.self
  )
}

struct Serve: AsyncParsableCommand {
  static let configuration = CommandConfiguration(abstract: "Run the KServe v2 inference server.")

  @Option(help: "Address to bind.") var host = "0.0.0.0"
  @Option(help: "Port (KServe/Triton HTTP default is 8000).") var port = 8000
  @Option(help: "Model directory from tools/onnx2mlx.py (graph.json + weights.safetensors).")
  var model = "Models/big_driving"

  func run() async throws {
    var logger = Logger(label: "bamyanggang")
    logger.logLevel = .info
    let engine = try Engine(modelDirectory: URL(fileURLWithPath: model))
    let status = await engine.snapshot()
    logger.info("model \(status.modelCheckpoint), device=\(Device.defaultDevice()); compiling…")
    let log = logger
    try await Server.run(engine: engine, host: host, port: port, logger: logger) {
      log.info("listening on \(host):\(port)")
    }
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
