import Foundation
import MLX

public struct StepResult: Sendable {
  public var outputs: [Float]      // empty when non-finite
  public var warm: Bool
  public var historyFrames: Int
  public var nonFinite: Bool
}

/// One driving session (= one OIP sequence): owns the model state between frames.
public final class Session {
  public let model: DrivingModel
  private var state: [MLXArray]
  private var lastSeq: Int?
  public private(set) var framesSinceReset = 0

  public init(model: DrivingModel) {
    self.model = model
    state = model.initialState()
  }

  public func reset() {
    state = model.initialState()
    framesSinceReset = 0
  }

  /// - frame: per-frame inputs keyed by name, already shaped/typed per `model.inputs`.
  /// - seq: client frame counter, if known. Gaps (frames the client skipped while a request
  ///   was in flight) are tolerated, the same way the on-device model keeps going through
  ///   dropped camera frames; resetting would cost a full re-warm.
  public private(set) var skippedFrames = 0

  public func step(_ frame: [String: MLXArray], seq: Int?, start: Bool) -> StepResult {
    if start { reset() }
    if let seq, let lastSeq, !start, seq > lastSeq + 1 { skippedFrames += seq - lastSeq - 1 }
    lastSeq = seq

    let (out, next) = model.step(frame, state: state)
    eval([out] + next)
    let outputs = out.asType(.float32).asArray(Float.self)

    guard outputs.allSatisfy(\.isFinite) else {
      // A poisoned feature queue would propagate forever; start over.
      reset()
      lastSeq = nil
      return StepResult(outputs: [], warm: false, historyFrames: 0, nonFinite: true)
    }
    state = next
    framesSinceReset += 1
    return StepResult(outputs: outputs, warm: framesSinceReset >= model.warmupFrames,
                      historyFrames: framesSinceReset, nonFinite: false)
  }
}
