import Foundation
import MLX

/// openpilot's stateful driving model: graph inputs named `state_X` are fed from the
/// previous step's `next_state_X` outputs; everything else comes from the client.
///
/// The folder decides how it runs: the ONNX graph through MLX on the GPU (`graph.json` + `weights.safetensors`, any model), or `NeuralModel`
/// on the Neural Engine (`graph.json` + `neural.mlmodelc`).
public final class DrivingModel {
  public let inputs: [TensorSpec]          // per-frame inputs (no state)
  public let states: [TensorSpec]          // state_* inputs
  public let outputSize: Int
  public let metadata: GraphMetadata

  /// Set when the folder is for the Neural Engine; there is no MLX graph then.
  public let neural: NeuralModel?
  private let mlx: MLXBackend?

  private final class MLXBackend {
    let graph: GraphExecutor
    let shouldCompile: Bool
    let feedOrder: [String]
    let resultOrder: [String]
    let sentRanges: [Range<Int>]
    private var compiledFullFn: (([MLXArray]) -> [MLXArray])?
    private var compiledSentFn: (([MLXArray]) -> [MLXArray])?

    init(graph: GraphExecutor, shouldCompile: Bool, feedOrder: [String], resultOrder: [String], sentRanges: [Range<Int>]) {
      self.graph = graph
      self.shouldCompile = shouldCompile
      self.feedOrder = feedOrder
      self.resultOrder = resultOrder
      self.sentRanges = sentRanges
    }

    func runFull(_ args: [MLXArray]) -> [MLXArray] {
      if let fn = compiledFullFn { return fn(args) }
      let graph = self.graph, feedOrder = self.feedOrder, resultOrder = self.resultOrder
      let body: ([MLXArray]) -> [MLXArray] = { arrays in
        let feeds = Dictionary(uniqueKeysWithValues: zip(feedOrder, arrays))
        let out = try! graph.run(feeds)
        return resultOrder.map { out[$0]! }
      }
      let fn: ([MLXArray]) -> [MLXArray]
      if shouldCompile {
        let traced: @Sendable ([MLXArray]) -> [MLXArray] = compile(inputs: [], outputs: [], shapeless: false, body)
        fn = { a in BigStack.run { traced(a) } }
      } else {
        fn = body
      }
      compiledFullFn = fn
      return fn(args)
    }

    /// Runs the graph and slices `sentRanges` + casts to fp32 + computes `isFinite(outputs).all()` on GPU
    /// inside the single compiled graph (1 sync, 9x smaller readback).
    func runSent(_ args: [MLXArray]) -> [MLXArray] {
      if let fn = compiledSentFn { return fn(args) }
      let graph = self.graph, feedOrder = self.feedOrder, resultOrder = self.resultOrder, ranges = self.sentRanges
      let body: ([MLXArray]) -> [MLXArray] = { arrays in
        let feeds = Dictionary(uniqueKeysWithValues: zip(feedOrder, arrays))
        let out = try! graph.run(feeds)
        let full = out["outputs"]!.reshaped([-1])
        let finite = isFinite(full).all()
        let sent: MLXArray
        if ranges.count == 1 && ranges[0] == 0..<full.size {
          sent = full.asType(.float32)
        } else {
          sent = concatenated(ranges.map { full[$0] }, axis: 0).asType(.float32)
        }
        return [sent, finite] + resultOrder.dropFirst().map { out[$0]! }
      }
      let fn: ([MLXArray]) -> [MLXArray]
      if shouldCompile {
        let traced: @Sendable ([MLXArray]) -> [MLXArray] = compile(inputs: [], outputs: [], shapeless: false, body)
        fn = { a in BigStack.run { traced(a) } }
      } else {
        fn = body
      }
      compiledSentFn = fn
      return fn(args)
    }
  }

  public init(directory: URL, compile shouldCompile: Bool = true) throws {
    let isNeural = NeuralModel.exists(in: directory)
    let loaded = isNeural ? nil : try GraphExecutor(directory: directory)
    let spec = try loaded?.spec ?? GraphSpec.load(from: directory)
    inputs = spec.inputs.filter { !$0.name.hasPrefix("state_") }
    states = spec.inputs.filter { $0.name.hasPrefix("state_") }
    metadata = spec.metadata
    outputSize = spec.outputs.first { $0.name == "outputs" }?.shape.last ?? 0

    neural = isNeural ? try NeuralModel(directory: directory) : nil
    BigStack.setRealtime(isNeural)
    guard let graph = loaded else {
      guard NeuralModel.supported.contains(spec.digest) else { throw NeuralError.unsupported("not a graph the Neural Engine is set up for") }
      mlx = nil
      return
    }

    let feedOrder = (inputs + states).map(\.name)
    let resultOrder = ["outputs"] + states.map { "next_\($0.name)" }
    let sentRanges: [Range<Int>]
    if let s = metadata.outputSlices["hidden_state"], let lo = s.first ?? nil, let hi = s.last ?? nil {
      sentRanges = [0..<lo, hi..<outputSize]
    } else {
      sentRanges = [0..<outputSize]
    }
    mlx = MLXBackend(graph: graph, shouldCompile: shouldCompile, feedOrder: feedOrder, resultOrder: resultOrder, sentRanges: sentRanges)
  }

  /// The MLX graph; not there for the Neural Engine.
  public var graph: GraphExecutor { mlx!.graph }

  /// How the model is run, for the log and the status endpoint.
  public var engineName: String { neural != nil ? "neural engine" : "mlx graph" }

  public var backend: String { neural == nil ? "mlx" : "coreml" }
  /// Only layouts whose turn columns Session knows how to clear support this request.
  var desireQueueIndex: Int? {
    states.firstIndex { $0.name == "state_desire_q" && $0.dtype == "float32" && $0.shape == [132, 1, 8] }
  }
  public var supportsClearTurnDesire: Bool { neural != nil || desireQueueIndex != nil }

  /// Whether MLX holds the weights, and so should keep its memory wired.
  public var usesMLX: Bool { mlx != nil }

  public var hiddenStateRange: Range<Int>? {
    guard let s = metadata.outputSlices["hidden_state"], let lo = s.first ?? nil, let hi = s.last ?? nil else { return nil }
    return lo..<hi
  }

  /// One frame's inputs, all zero.
  var blankFrame: [String: Data] {
    Dictionary(uniqueKeysWithValues: inputs.map { ($0.name, Data(count: $0.shape.reduce(1, *) * Self.dtype($0.dtype).size)) })
  }

  public func initialState() -> [MLXArray] {
    states.map { MLXArray.zeros($0.shape, dtype: Self.dtype($0.dtype)) }
  }

  /// One step through MLX. `frame` is keyed by input name.
  public func step(_ frame: [String: MLXArray], state: [MLXArray]) -> (outputs: MLXArray, state: [MLXArray]) {
    let args = inputs.map { frame[$0.name]! } + state
    let res = mlx!.runFull(args)
    return (res[0].reshaped([-1]), Array(res.dropFirst()))
  }

  /// One step through MLX returning only the sent output slices (fp32) and a GPU-computed finiteness flag
  /// across the full output tensor (including `hidden_state`).
  public func stepSent(_ frame: [String: MLXArray], state: [MLXArray]) -> (sent: MLXArray, allFinite: MLXArray, state: [MLXArray]) {
    let args = inputs.map { frame[$0.name]! } + state
    let res = mlx!.runSent(args)
    return (res[0], res[1], Array(res.dropFirst(2)))
  }

  /// The default sent output ranges (everything except `hidden_state`).
  public var defaultSentRanges: [Range<Int>] {
    if let hidden = hiddenStateRange { return [0..<hidden.lowerBound, hidden.upperBound..<outputSize] }
    return [0..<outputSize]
  }

  public static func dtype(_ numpyName: String) -> DType {
    switch numpyName {
    case "uint8": .uint8
    case "float16": .float16
    case "int32": .int32
    case "int64": .int64
    case "bool": .bool
    default: .float32
    }
  }
}

public enum MLXRuntime {
  /// Human-readable default MLX device, e.g. "Device(gpu, 0)".
  public static var deviceDescription: String { "\(Device.defaultDevice())" }
}

/// Runs a closure synchronously on a thread with a large stack. One long-lived thread, so a step
/// doesn't pay for creating a thread (and its stack) every frame.
enum BigStack {
  static let size = 512 << 20
  private static let worker = Worker()

  static func run<T>(_ body: @escaping () -> T) -> T {
    let box = ResultBox<T>()
    worker.perform { box.value = body() }
    return box.value!
  }

  /// Real-time scheduling for the worker, or the usual back. Core ML runs a step as several requests and the thread waits for
  /// each: at 20 Hz, with everything half asleep in between, late wake-ups made 10-30 ms outliers. MLX waits once.
  static func setRealtime(_ on: Bool) {
    run {
      var timebase = mach_timebase_info_data_t()
      mach_timebase_info(&timebase)
      func ticks(_ ms: Double) -> UInt32 { UInt32(ms * 1e6 * Double(timebase.denom) / Double(timebase.numer)) }
      let thread = mach_thread_self()
      defer { mach_port_deallocate(mach_task_self_, thread) }
      if on {
        var policy = thread_time_constraint_policy_data_t(period: ticks(50), computation: ticks(8), constraint: ticks(25), preemptible: 1)
        let n = MemoryLayout.size(ofValue: policy) / MemoryLayout<integer_t>.size
        _ = withUnsafeMutablePointer(to: &policy) { $0.withMemoryRebound(to: integer_t.self, capacity: n) {
          thread_policy_set(thread, thread_policy_flavor_t(THREAD_TIME_CONSTRAINT_POLICY), $0, mach_msg_type_number_t(n))
        } }
      } else {
        var policy = thread_standard_policy_data_t()
        _ = withUnsafeMutablePointer(to: &policy) { $0.withMemoryRebound(to: integer_t.self, capacity: 1) { thread_policy_set(thread, thread_policy_flavor_t(THREAD_STANDARD_POLICY), $0, 0) } }
      }
    }
  }

  private final class ResultBox<T>: @unchecked Sendable {
    var value: T?
  }

  private final class Worker: @unchecked Sendable {
    private let gate = DispatchSemaphore(value: 1)
    private let go = DispatchSemaphore(value: 0)
    private let done = DispatchSemaphore(value: 0)
    private var job: (() -> Void)?

    init() {
      let thread = Thread { [unowned self] in self.loop() }
      thread.stackSize = BigStack.size
      thread.qualityOfService = .userInteractive  // it encodes the GPU work for every frame
      thread.start()
    }

    func perform(_ body: @escaping () -> Void) {
      gate.wait()
      job = body
      go.signal()
      done.wait()
      gate.signal()
    }

    private func loop() {
      while true {
        go.wait()
        // this thread never ends, so nothing autoreleased on it would either
        autoreleasepool { job?() }
        // let go of what the job captured before the caller goes on
        job = nil
        done.signal()
      }
    }
  }
}
