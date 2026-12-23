import ArgumentParser
import BamyanggangCore
import Foundation

struct NeuralBench: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "neural-bench",
    abstract: "Time a Neural Engine model the way a drive runs it, one frame at a time at a fixed rate, with and without a CPU core kept awake.")

  @Option(help: "Model directory (graph.json + neural.mlmodelc).") var model: String
  @Option(help: "Raw frames, [n][2][6][128][256] bytes. Default: random ones.") var frames: String?
  @Option(help: "Frames per second; 0 runs back to back.") var hz = 20.0
  @Option(help: "Seconds of each round.") var seconds = 15.0
  @Option(help: "Rounds: with the core awake, without, with, ...") var rounds = 4
  @Flag(help: "Only rounds without it.") var noCompanion = false

  func run() throws {
    let driving = try DrivingModel(directory: URL(fileURLWithPath: model)), size = 2 * 6 * 128 * 256
    guard let neural = driving.neural else { throw ValidationError("not a Neural Engine model folder") }
    var random = SystemRandomNumberGenerator()
    let clip = try frames.map { try Data(contentsOf: URL(fileURLWithPath: $0), options: .alwaysMapped) } ?? Data((0..<(size * 8 / 8)).flatMap { _ in withUnsafeBytes(of: random.next()) { Array($0) } })
    let images = (0..<min(clip.count / size, 600)).map { Data(clip[($0 * size)..<(($0 + 1) * size)]) }
    func floats(_ v: [Float]) -> Data { v.withUnsafeBytes { Data($0) } }
    let rest = ["desire": floats([Float](repeating: 0, count: 8)), "traffic_convention": floats([1, 0]), "action_t": floats([0.286, 0.875])]
    var reference: [[Float]] = []
    print("core kept awake |  mean   p50   p95   p99   max ms | outputs")
    for round in 0..<rounds {
      neural.usesCompanion = !noCompanion && round % 2 == 0
      let session = Session(model: driving)
      var ms: [Double] = [], outputs: [[Float]] = [], next = DispatchTime.now().uptimeNanoseconds
      for i in 0..<max(60, Int(seconds * (hz > 0 ? hz : 50))) {
        let now = DispatchTime.now().uptimeNanoseconds
        if hz > 0, now < next { usleep(UInt32((next - now) / 1000)) }
        if hz > 0 { next = max(next + UInt64(1e9 / hz), DispatchTime.now().uptimeNanoseconds) }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = try session.step(rest.merging(["new_img": images[i % images.count]]) { $1 }, seq: i, start: i == 0)
        if i >= 30 { ms.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6) }
        if i < 60 { outputs.append(result.outputs) }
      }
      if reference.isEmpty { reference = outputs }
      let same = zip(outputs, reference).allSatisfy { zip($0, $1).allSatisfy { $0.bitPattern == $1.bitPattern } }
      let s = ms.sorted(), at = { (q: Double) in s[min(s.count - 1, Int(Double(s.count) * q))] }
      print(String(format: "%@ | %5.1f %5.1f %5.1f %5.1f %5.1f    | %@", neural.usesCompanion ? "yes            " : "no             ", ms.reduce(0, +) / Double(ms.count), at(0.5), at(0.95), at(0.99), s.last!,
                   round == 0 ? "first 60 frames kept to compare" : same ? "the same bits" : "DIFFERENT"))
    }
  }
}
