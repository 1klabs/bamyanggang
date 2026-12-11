import Foundation
import MLX

public struct StepResult: Sendable {
  public var outputs: [Float]      // empty when non-finite
  public var historyFrames: Int
  public var nonFinite: Bool
}

/// One driving session (= one OIP sequence): owns the model state between frames.
public final class Session {
  public let model: DrivingModel
  private var state: State
  public private(set) var lastSeq: Int?
  public private(set) var framesSinceReset = 0

  public init(model: DrivingModel) {
    self.model = model
    state = Self.initialState(model)
  }

  private enum State {
    case mlx([MLXArray])
    case neural(NeuralModel, NeuralModel.State)
  }

  private static func initialState(_ model: DrivingModel) -> State {
    if let neural = model.neural { .neural(neural, NeuralModel.State()) } else { .mlx(model.initialState()) }
  }

  /// Neural Engine only: the last step's parts, in ms.
  public var neuralTimes: (prepare: Double, predict: Double, read: Double)? { model.neural?.lastTimes }

  /// Throwaway steps before the first real frame, which would otherwise wait for MLX to compile the graph. Throws if the model can't run,
  /// or if a Neural Engine model turns out to run on the CPU.
  public static func warmUp(_ model: DrivingModel) throws {
    let session = Session(model: model)
    let frame = Dictionary(uniqueKeysWithValues: model.inputs.map {
      ($0.name, Data(count: $0.shape.reduce(1, *) * DrivingModel.dtype($0.dtype).size))
    })
    let times = try (0..<3).map { i in
      let start = DispatchTime.now().uptimeNanoseconds
      _ = try session.step(frame, seq: i, start: i == 0)
      return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }
    if model.neural != nil { try NeuralModel.check(fastest: times.min()!) }
  }

  public func reset() {
    state = Self.initialState(model)
    framesSinceReset = 0
  }

  /// - frame: per-frame inputs keyed by name, the little-endian bytes of `model.inputs`.
  /// - seq: client frame counter, if known. A gap (a frame lost on the way) just leaves a hole in
  ///   the history, like a camera frame modeld drops when a slow model can't keep up.
  public private(set) var skippedFrames = 0

  public func step(_ frame: [String: Data], seq: Int?, start: Bool) throws -> StepResult {
    if start { reset() }
    if let seq, let lastSeq, !start, seq > lastSeq + 1 { skippedFrames += seq - lastSeq - 1 }
    lastSeq = seq

    let outputs: [Float], next: State
    switch state {
    case .neural(let neural, let queues):
      outputs = try BigStack.run { Result { try neural.step(frame, state: queues) } }.get()
      next = state
    case .mlx(let arrays):
      let feeds = Dictionary(uniqueKeysWithValues: model.inputs.map { ($0.name, MLXArray(frame[$0.name]!, $0.shape, dtype: DrivingModel.dtype($0.dtype))) })
      let (out, new) = model.step(feeds, state: arrays)
      eval([out] + new)
      outputs = out.asType(.float32).asArray(Float.self)
      next = .mlx(new)
    }

    guard outputs.allSatisfy(\.isFinite) else {
      // A poisoned feature queue would propagate forever; start over.
      reset()  // keeps lastSeq: the next frame runs at once, on an empty history
      return StepResult(outputs: [], historyFrames: 0, nonFinite: true)
    }
    state = next
    framesSinceReset += 1
    return StepResult(outputs: outputs, historyFrames: framesSinceReset, nonFinite: false)
  }
}
