import Foundation
import MLX
import BamyanggangCore
import BamyanggangProtocol

/// Point-in-time view of the engine for the UI.
public struct EngineStatus: Sendable, Equatable {
  public var modelCheckpoint = ""
  public var backend = ""
  public var requests = 0
  /// infer request / response bodies, for the bandwidth figure
  public var bytesIn = 0
  public var bytesOut = 0
  public var errors = 0
  public var lastRequest: Date?
  public var lastClient: String?
  public var sequenceId: Int?
  /// loaded and warmed up (graph compiled), set before the server listens
  public var ready = false
  public var historyFrames = 0
  public var inferP50Ms: Double?
  public var inferP99Ms: Double?
  /// Most recent inference times, oldest first (for the dashboard chart).
  public var recentLatencyMs: [Double] = []
  /// one reading a second, oldest first (the last 10 minutes)
  public var recentThermal: [ThermalReading] = []
  /// thermal pressure changes, oldest first: when throttling started and stopped
  public var thermalEvents: [ThermalEvent] = []

  public init() {}
}

/// Serializes all MLX work and owns the sequence -> session map.
public actor Engine {
  public static let modelName = "driving_policy"
  /// A single comma drives one sequence at a time; keep a couple around for reconnect overlap.
  private static let maxSessions = 2
  private static let latencyWindow = 200
  /// The device keeps several requests in flight, so a frame can arrive before the one ahead of
  /// it; it waits this long for its turn before the missing one counts as lost.
  private static let reorderWindowNs: UInt64 = 150_000_000
  /// a gap this long between frames ends a drive, for `ThermalEvent.servingSeconds`
  private static let servingGapNs: UInt64 = 5_000_000_000
  private static let thermalWindow = 600
  private static let thermalEventsKept = 20

  private let model: DrivingModel
  private var sessions: [Int: (session: Session, lastUsed: UInt64)] = [:]
  private var status = EngineStatus()
  private var latencies: [Double] = []
  private let started = DispatchTime.now().uptimeNanoseconds
  /// when the comma's current unbroken stream of frames began
  private var servingSince: UInt64?
  private var lastFrame: UInt64 = 0
  /// inference times since the last thermal reading
  private var sinceThermal: [Double] = []

  let inputs: [TensorMetadata]
  let outputs: [TensorMetadata]
  /// The output ranges sent to the device, and their output_slices: everything but hidden_state,
  /// which only feeds the model's own history (kept here), so the device never reads it.
  private let sentRanges: [Range<Int>]
  private let sentSlices: [String: [Int?]]

  /// Loads `graph.json` + `weights.safetensors` from `modelDirectory` (see tools/onnx2mlx.py).
  /// Memory to keep wired (resident) while serving: the weights, plus as much again for
  /// activations, the model state and MLX's buffer cache.
  public nonisolated let residentBytes: Int

  public init(modelDirectory: URL) throws {
    model = try DrivingModel(directory: modelDirectory)
    let weights = modelDirectory.appendingPathComponent("weights.safetensors")
    residentBytes = 2 * ((try? FileManager.default.attributesOfItem(atPath: weights.path)[.size] as? Int) ?? 0)
    // Same names/shapes as the non-state inputs of openpilot's stateful driving ONNX;
    // state_* tensors stay on the server (Triton-style implicit sequence state).
    inputs = try model.inputs.map { spec in
      guard let dt = Datatype(numpy: spec.dtype) else { throw InferError.missingInput("unsupported dtype \(spec.dtype)") }
      return TensorMetadata(name: spec.name, datatype: dt, shape: spec.shape)
    }
    let size = model.outputSize
    if let hidden = model.hiddenStateRange {
      sentRanges = [0..<hidden.lowerBound, hidden.upperBound..<size]
      sentSlices = model.metadata.outputSlices.filter { $0.key != "hidden_state" }.mapValues { bounds in
        bounds.map { $0.map { $0 >= hidden.upperBound ? $0 - hidden.count : $0 } }
      }
    } else {
      sentRanges = [0..<size]
      sentSlices = model.metadata.outputSlices
    }
    outputs = [TensorMetadata(name: "outputs", datatype: .fp32, shape: [1, sentRanges.reduce(0) { $0 + $1.count }])]
    status.modelCheckpoint = model.metadata.modelCheckpoint
    status.backend = "mlx"
  }

  /// Runs throwaway steps so MLX traces/compiles the graph before the first real request,
  /// which would otherwise blow the client's per-frame deadline.
  public func warmup() {
    let session = Session(model: model)
    let frame = Dictionary(uniqueKeysWithValues: model.inputs.map {
      ($0.name, MLXArray.zeros($0.shape, dtype: DrivingModel.dtype($0.dtype)))
    })
    for i in 0..<3 { _ = session.step(frame, seq: i, start: i == 0) }
    status.ready = true
  }

  public func snapshot() -> EngineStatus {
    var s = status
    s.recentLatencyMs = Array(latencies.suffix(120))
    if !latencies.isEmpty {
      let sorted = latencies.sorted()
      s.inferP50Ms = sorted[sorted.count / 2]
      s.inferP99Ms = sorted[min(sorted.count - 1, sorted.count * 99 / 100)]
    }
    return s
  }

  /// Samples the temperature sensors once a second until cancelled, logging while the comma is
  /// streaming (see `ThermalLog`). The sensor reads happen off the actor, between inferences.
  public nonisolated func monitorThermals() async {
    let sensors = ThermalSensors()
    let log = ThermalLog()
    while !Task.isCancelled {
      let row = await recordThermal(sensors.read())
      if let row { log.append(row) }
      try? await Task.sleep(for: .seconds(1))
    }
  }

  private func recordThermal(_ reading: ThermalReading) -> ThermalRow? {
    let now = DispatchTime.now().uptimeNanoseconds
    let uptime = Double(now - started) / 1e9
    let serving = servingSince.flatMap { now - lastFrame < Self.servingGapNs ? Double(now - $0) / 1e9 : nil }
    let previous = status.recentThermal.last?.pressure ?? .nominal
    let changed = reading.pressure != previous
    if changed {
      status.thermalEvents.append(ThermalEvent(uptimeSeconds: uptime, pressure: reading.pressure,
                                               socMaxTempC: reading.socMaxTempC, servingSeconds: serving))
      status.thermalEvents = Array(status.thermalEvents.suffix(Self.thermalEventsKept))
    }
    status.recentThermal = Array((status.recentThermal + [reading]).suffix(Self.thermalWindow))
    let frames = sinceThermal
    sinceThermal.removeAll(keepingCapacity: true)
    guard !frames.isEmpty || changed || reading.pressure.isThrottling else { return nil }
    return ThermalRow(date: Date(), uptimeSeconds: uptime, reading: reading, frames: frames.count,
                      inferMeanMs: frames.isEmpty ? nil : frames.reduce(0, +) / Double(frames.count),
                      inferMaxMs: frames.max(), servingSeconds: serving)
  }

  /// For `GET /bamyanggang/v1/status` (remote dashboards).
  public func serverStatus() -> ServerStatus {
    let s = snapshot()
    return ServerStatus(
      modelName: model.metadata.modelName, modelCheckpoint: s.modelCheckpoint, backend: s.backend, ready: s.ready,
      uptimeSeconds: Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9,
      requests: s.requests, errors: s.errors, bytesIn: s.bytesIn, bytesOut: s.bytesOut, lastClient: s.lastClient,
      secondsSinceLastRequest: s.lastRequest.map { Date().timeIntervalSince($0) }, historyFrames: s.historyFrames,
      inferP50Ms: s.inferP50Ms, inferP99Ms: s.inferP99Ms, recentLatencyMs: s.recentLatencyMs,
      thermal: s.recentThermal.last.map {
        ThermalStatus(socTempC: $0.socTempC, socMaxTempC: $0.socMaxTempC, batteryTempC: $0.batteryTempC,
                      pressure: $0.pressure, events: s.thermalEvents)
      })
  }

  func recordError() {
    status.errors += 1
  }

  func recordTraffic(in received: Int, out sent: Int) {
    status.bytesIn += received
    status.bytesOut += sent
  }

  func modelMetadata() throws -> ModelMetadataResponse {
    let slices = String(decoding: try JSONEncoder().encode(sentSlices), as: UTF8.self)
    var parameters: [String: Parameter] = [
      "model_checkpoint": .string(model.metadata.modelCheckpoint),
      "output_slices": .string(slices),
      "stateful": .bool(true),
    ]
    if let name = model.metadata.modelName {
      parameters["model_name"] = .string(name)
    }
    return ModelMetadataResponse(
      name: Self.modelName, versions: ["1"], platform: "mlx", inputs: inputs, outputs: outputs,
      parameters: parameters)
  }

  func infer(_ req: DecodedInferRequest, client: String?) async throws -> (InferResponse, [String: [Float]]) {
    await waitForTurn(req)
    let params = req.request.parameters ?? [:]
    let sequenceId = params["sequence_id"]?.int ?? 0
    let start = params["sequence_start"]?.bool ?? false
    let seq = req.request.id.flatMap(Int.init)
    // A frame older than one already run (it lost the 150ms reorder wait) would push stale features
    // into the history queue; its answer is too late for modeld anyway. Only for clients that name their
    // sequence: a bare OIP client's id is opaque (constant, or restarting from 0).
    if !start, params["sequence_id"] != nil, let seq, let last = sessions[sequenceId]?.session.lastSeq, seq <= last {
      throw InferError.staleFrame(seq: seq, last: last)
    }
    let t0 = DispatchTime.now().uptimeNanoseconds
    var frame: [String: MLXArray] = [:]
    for (meta, spec) in zip(inputs, model.inputs) {
      frame[meta.name] = MLXArray(try req.tensor(meta), spec.shape, dtype: DrivingModel.dtype(spec.dtype))
    }

    let session = self.session(for: sequenceId, start: start)
    let result = session.step(frame, seq: seq, start: start)
    if params["sequence_end"]?.bool == true { sessions[sequenceId] = nil }

    let t1 = DispatchTime.now().uptimeNanoseconds
    let micros = (t1 - t0) / 1000
    if servingSince == nil || t1 - lastFrame >= Self.servingGapNs { servingSince = t1 }
    lastFrame = t1
    sinceThermal.append(Double(micros) / 1000)
    latencies.append(Double(micros) / 1000)
    if latencies.count > Self.latencyWindow { latencies.removeFirst(latencies.count - Self.latencyWindow) }
    status.requests += 1
    status.lastRequest = Date()
    status.lastClient = client
    status.sequenceId = sequenceId
    status.historyFrames = result.historyFrames
    if result.nonFinite { status.errors += 1 }

    let sent = result.outputs.isEmpty ? [] : sentRanges.flatMap { result.outputs[$0] }
    let response = InferResponse(
      modelName: Self.modelName, id: req.request.id,
      parameters: [
        "history_frames": .int(result.historyFrames),
        "non_finite": .bool(result.nonFinite),
        "infer_us": .int(Int(micros)),
      ],
      outputs: [InferOutputTensor(name: "outputs", shape: [1, sent.count], datatype: .fp32,
                                  data: req.wantsBinary("outputs") ? nil : sent)])
    return (response, req.wantsBinary("outputs") ? ["outputs": sent] : [:])
  }

  /// Holds a frame (actor reentrancy lets the others in) until its sequence has stepped the frame
  /// before it, or its sequence's first frame has arrived.
  private func waitForTurn(_ req: DecodedInferRequest) async {
    let params = req.request.parameters ?? [:]
    guard params["sequence_start"]?.bool != true, let seq = req.request.id.flatMap(Int.init) else { return }
    let id = params["sequence_id"]?.int ?? 0
    let deadline = DispatchTime.now().uptimeNanoseconds + Self.reorderWindowNs
    while DispatchTime.now().uptimeNanoseconds < deadline {
      // No session (evicted, or its first frame still on the way): nothing to wait for.
      guard let last = sessions[id]?.session.lastSeq else { return }
      if seq <= last + 1 { return }
      try? await Task.sleep(nanoseconds: 500_000)
    }
  }

  private func session(for id: Int, start: Bool) -> Session {
    let now = DispatchTime.now().uptimeNanoseconds
    if !start, let existing = sessions[id] {
      sessions[id]?.lastUsed = now
      return existing.session
    }
    if sessions[id] == nil, sessions.count >= Self.maxSessions,
       let oldest = sessions.min(by: { $0.value.lastUsed < $1.value.lastUsed }) {
      sessions[oldest.key] = nil
    }
    let session = Session(model: model)
    sessions[id] = (session, now)
    return session
  }
}
