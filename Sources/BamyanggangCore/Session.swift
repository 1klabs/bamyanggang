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
    if let neural = model.neural { .neural(neural, neural.makeState()) } else { .mlx(model.initialState()) }
  }

  /// Neural Engine only: the last step's parts, in ms.
  public var neuralTimes: (prepare: Double, predict: Double, read: Double)? { model.neural?.lastTimes }

  /// Throwaway steps before the first real frame, which would otherwise wait for MLX to compile the graph. Throws if the model can't run,
  /// or if a Neural Engine model turns out to run on the CPU.
  public static func warmUp(_ model: DrivingModel) throws {
    let session = Session(model: model)
    let times = try (0..<3).map { _ in
      let start = DispatchTime.now().uptimeNanoseconds
      try session.stepBlank()
      return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }
    if model.neural != nil { try NeuralModel.check(fastest: times.min()!) }
  }

  /// A step on zeros, for the time it takes: for a session that no real frame goes to.
  public func stepBlank() throws {
    _ = try step(model.blankFrame, seq: nil, start: false, outputRanges: model.defaultSentRanges)
  }

  public func reset() {
    state = Self.initialState(model)
    framesSinceReset = 0
  }

  /// - frame: per-frame inputs keyed by name, the little-endian bytes of `model.inputs`.
  /// - seq: client frame counter, if known. A gap (a frame lost on the way) just leaves a hole in
  ///   the history, like a camera frame modeld drops when a slow model can't keep up.
  public private(set) var skippedFrames = 0

  /// A turn can be pulsed again just before it ends. Clear only the two turn
  /// columns. This frame's pulse is appended afterwards, and all other state survives.
  static func clearTurns(in history: inout [Float]) {
    for offset in stride(from: 0, to: history.count, by: 8) {
      history[offset + 1] = 0
      history[offset + 2] = 0
    }
  }

  public func step(_ frame: [String: Data], seq: Int?, start: Bool, clearTurnDesire: Bool = false) throws -> StepResult {
    try step(frame, seq: seq, start: start, outputRanges: nil, clearTurnDesire: clearTurnDesire)
  }

  /// Like `step(_:seq:start:)`, but when `outputRanges` is non-nil only returns the concatenated slices
  /// while still verifying finiteness over the full output tensor (including hidden_state).
  public func step(_ frame: [String: Data], seq: Int?, start: Bool, outputRanges: [Range<Int>]?, clearTurnDesire: Bool = false) throws -> StepResult {
    if start { reset() }
    if let seq, let lastSeq, !start, seq > lastSeq + 1 { skippedFrames += seq - lastSeq - 1 }
    lastSeq = seq

    let outputs: [Float], next: State, nonFinite: Bool
    switch state {
    case .neural(let neural, let queues):
      if clearTurnDesire && !start { Self.clearTurns(in: &queues.desire) }
      let r = try BigStack.run { Result { try neural.stepRanges(frame, state: queues, ranges: outputRanges) } }.get()
      outputs = r.outputs
      nonFinite = r.nonFinite
      next = state
    case .mlx(var arrays):
      if clearTurnDesire && !start, let i = model.desireQueueIndex {
        // The previous step has been evaluated. Copy just this 4 KiB queue;
        // avoid compiling a new scatter operation on the first turn.
        var history = arrays[i].asArray(Float.self)
        Self.clearTurns(in: &history)
        arrays[i] = MLXArray(history, arrays[i].shape)
      }
      let feeds = Dictionary(uniqueKeysWithValues: model.inputs.map { ($0.name, MLXArray(frame[$0.name]!, $0.shape, dtype: DrivingModel.dtype($0.dtype))) })
      if let outputRanges, outputRanges == model.defaultSentRanges {
        let (sent, finite, new) = model.stepSent(feeds, state: arrays)
        eval([sent, finite] + new)
        if finite.item(Bool.self) {
          outputs = sent.asArray(Float.self)
          nonFinite = false
        } else {
          outputs = []
          nonFinite = true
        }
        next = .mlx(new)
      } else {
        let (out, new) = model.step(feeds, state: arrays)
        eval([out] + new)
        let all = out.asType(.float32).asArray(Float.self)
        if all.allSatisfy(\.isFinite) {
          if let outputRanges {
            let total = outputRanges.reduce(0) { $0 + $1.count }
            var sliced = [Float]()
            sliced.reserveCapacity(total)
            for r in outputRanges { sliced.append(contentsOf: all[r]) }
            outputs = sliced
          } else {
            outputs = all
          }
          nonFinite = false
        } else {
          outputs = []
          nonFinite = true
        }
        next = .mlx(new)
      }
    }

    guard !nonFinite else {
      // A poisoned feature queue would propagate forever; start over.
      reset()  // keeps lastSeq: the next frame runs at once, on an empty history
      return StepResult(outputs: [], historyFrames: 0, nonFinite: true)
    }
    state = next
    framesSinceReset += 1
    return StepResult(outputs: outputs, historyFrames: framesSinceReset, nonFinite: false)
  }
}
