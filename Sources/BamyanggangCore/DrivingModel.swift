import Foundation
import MLX

/// openpilot's stateful driving model: graph inputs named `state_X` are fed from the
/// previous step's `next_state_X` outputs; everything else comes from the client.
public final class DrivingModel {
  public let graph: GraphExecutor
  public let inputs: [TensorSpec]          // per-frame inputs (no state)
  public let states: [TensorSpec]          // state_* inputs
  public let outputSize: Int
  public let metadata: GraphMetadata
  /// Frames after a reset until every state queue holds only real data.

  private let compiled: ([MLXArray]) -> [MLXArray]
  private let feedOrder: [String]
  private let resultOrder: [String]

  public init(directory: URL, compile shouldCompile: Bool = true) throws {
    graph = try GraphExecutor(directory: directory)
    let spec = graph.spec
    inputs = spec.inputs.filter { !$0.name.hasPrefix("state_") }
    states = spec.inputs.filter { $0.name.hasPrefix("state_") }
    metadata = spec.metadata
    outputSize = spec.outputs.first { $0.name == "outputs" }?.shape.last ?? 0

    feedOrder = (inputs + states).map(\.name)
    resultOrder = ["outputs"] + states.map { "next_\($0.name)" }
    let graph = graph, feedOrder = feedOrder, resultOrder = resultOrder
    let body: ([MLXArray]) -> [MLXArray] = { arrays in
      let feeds = Dictionary(uniqueKeysWithValues: zip(feedOrder, arrays))
      let out = try! graph.run(feeds)
      return resultOrder.map { out[$0]! }
    }
    if shouldCompile {
      let traced: @Sendable ([MLXArray]) -> [MLXArray] = compile(inputs: [], outputs: [], shapeless: false, body)
      // mlx's compile walks the graph recursively; this graph is deep enough to overflow a
      // default (512KB-8MB) thread stack, so trace and run it on a thread with a big one.
      compiled = { args in BigStack.run { traced(args) } }
    } else {
      compiled = body
    }
  }

  public var hiddenStateRange: Range<Int>? {
    guard let s = metadata.outputSlices["hidden_state"], let lo = s.first ?? nil, let hi = s.last ?? nil else { return nil }
    return lo..<hi
  }

  public func initialState() -> [MLXArray] {
    states.map { MLXArray.zeros($0.shape, dtype: Self.dtype($0.dtype)) }
  }

  /// One model step. `frame` is keyed by input name.
  public func step(_ frame: [String: MLXArray], state: [MLXArray]) -> (outputs: MLXArray, state: [MLXArray]) {
    let args = inputs.map { frame[$0.name]! } + state
    let res = compiled(args)
    return (res[0].reshaped([-1]), Array(res.dropFirst()))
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

  private final class ResultBox<T>: @unchecked Sendable {
    var value: T?
  }

  private final class Worker: @unchecked Sendable {
    private let lock = NSCondition()
    private var jobs: [() -> Void] = []

    init() {
      let thread = Thread { [unowned self] in self.loop() }
      thread.stackSize = BigStack.size
      thread.qualityOfService = .userInteractive  // it encodes the GPU work for every frame
      thread.start()
    }

    func perform(_ body: @escaping () -> Void) {
      let done = DispatchSemaphore(value: 0)
      lock.lock()
      jobs.append { body(); done.signal() }
      lock.signal()
      lock.unlock()
      done.wait()
    }

    private func loop() {
      while true {
        lock.lock()
        while jobs.isEmpty { lock.wait() }
        let job = jobs.removeFirst()
        lock.unlock()
        job()
      }
    }
  }
}
