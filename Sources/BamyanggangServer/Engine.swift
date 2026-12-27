import Foundation
import MLX
import BamyanggangCore
import BamyanggangProtocol

/// Point-in-time view of the engine for the UI.
public struct EngineStatus: Sendable, Equatable {
  public var modelName: String?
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
  /// a comma has connected, and its first frame is still to come (see `Engine.standBy`)
  public var isStandingBy = false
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
  private var standingBy: Task<Void, Never>?
  /// when a client last asked whether the server is ready
  private var readyAsked: [String?: UInt64] = [:]
  /// macOS lets go of the model between 5 and 15 s after its last step (M2). A frame that arrives during one of these waits for it, 30 ms at most: one in 35 does.
  private static let standByStep = Duration.seconds(1), standByFor = Duration.seconds(120)
  private static let readyCountsNs: UInt64 = 10_000_000_000
  /// the frames since the last thermal reading, in ms: the model's step, and from their first bytes until all of them was there and until the answer was ready
  private var sinceThermal: [(step: Double, arrive: Double, server: Double)] = []
  private var standBySteps: [Double] = []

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
    // Core ML keeps its own copy of a Neural Engine model
    residentBytes = model.neural != nil ? 0 : 2 * ((try? FileManager.default.attributesOfItem(atPath: weights.path)[.size] as? Int) ?? 0)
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
    status.modelName = model.metadata.modelName
    status.modelCheckpoint = model.metadata.modelCheckpoint
    status.backend = model.backend
  }

  /// Until this is done the server isn't ready.
  public func warmup() throws {
    try Session.warmUp(model)
    status.ready = true
  }

  func recordReady(client: String?) {
    let now = DispatchTime.now().uptimeNanoseconds
    readyAsked = readyAsked.filter { now - $0.value < Self.readyCountsNs }
    readyAsked[client] = now
  }

  /// When a drive begins, modeld asks whether the server is ready and then for the model. Its settings only ask for the model, every few seconds, and what
  /// watches a server only whether it is ready.
  func standByIfReadyWasAsked(client: String?) {
    guard let asked = readyAsked.removeValue(forKey: client), DispatchTime.now().uptimeNanoseconds - asked < Self.readyCountsNs else { return }
    standBy()
  }

  /// Steps on zeros until the first frame comes, for `standByFor` at most. The comma sends that one up to 24 s after it connected. By then macOS has let go of
  /// a Neural Engine model's memory, and the first step waited until it was back: 48 to 351 ms in drives with an M2, 80 to 434 with an M1 (8 GB). The comma
  /// waits 100 ms for an answer. Then its own small model drives, and it takes the big one back only after more than 6 s in which every answer came before the
  /// next frame.
  private func standBy() {
    guard model.neural != nil else { return }  // MLX's memory stays wired
    standingBy?.cancel()
    status.isStandingBy = true
    standingBy = Task {  // on this actor, so never at the same time as a frame
      let session = Session(model: model), until = ContinuousClock.now + Self.standByFor
      while !Task.isCancelled, ContinuousClock.now < until {
        let start = DispatchTime.now().uptimeNanoseconds
        if start - lastFrame > 1_000_000_000 {  // someone else's frames keep the model as well, and shouldn't wait
          if (try? session.stepBlank()) != nil { standBySteps.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6) }
        }
        try? await Task.sleep(for: Self.standByStep)
      }
      if !Task.isCancelled { status.isStandingBy = false }
    }
  }

  func endStandBy() {
    standingBy?.cancel()
    standingBy = nil
    status.isStandingBy = false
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
      let row = await recordThermal(sensors.read(), lowPower: ProcessInfo.processInfo.isLowPowerModeEnabled)
      if let row { log.append(row) }
      try? await Task.sleep(for: .seconds(1))
    }
  }

  private func recordThermal(_ reading: ThermalReading, lowPower: Bool) -> ThermalRow? {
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
    let frames = sinceThermal, steps = standBySteps
    sinceThermal.removeAll(keepingCapacity: true)
    standBySteps.removeAll()
    guard !frames.isEmpty || !steps.isEmpty || changed || reading.pressure.isThrottling else { return nil }
    return ThermalRow(date: Date(), uptimeSeconds: uptime, reading: reading, frames: frames.count,
                      inferMeanMs: frames.isEmpty ? nil : frames.reduce(0) { $0 + $1.step } / Double(frames.count),
                      inferMaxMs: frames.map(\.step).max(), servingSeconds: serving,
                      arriveMeanMs: frames.isEmpty ? nil : frames.reduce(0) { $0 + $1.arrive } / Double(frames.count),
                      arriveMaxMs: frames.map(\.arrive).max(), serverMaxMs: frames.map(\.server).max(),
                      lowPower: lowPower, standByMaxMs: steps.max())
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

  /// A frame's answer is ready: its size, and the times that `sinceThermal` keeps. One call, as the answer waits for it.
  func recordAnswer(out sent: Int, step: Double, arrive: Double, server: Double) {
    recordTraffic(in: 0, out: sent)
    sinceThermal.append((step, arrive, server))
  }

  func modelMetadata() throws -> ModelMetadataResponse {
    let slices = String(decoding: try JSONEncoder().encode(sentSlices), as: UTF8.self)
    var parameters: [String: Parameter] = [
      "model_checkpoint": .string(model.metadata.modelCheckpoint),
      "output_slices": .string(slices),
      "stateful": .bool(true),
      "clear_turn_desire": .bool(model.supportsClearTurnDesire),
    ]
    if let name = model.metadata.modelName {
      parameters["model_name"] = .string(name)
    }
    return ModelMetadataResponse(
      name: Self.modelName, versions: ["1"], platform: model.backend, inputs: inputs, outputs: outputs,
      parameters: parameters)
  }

  /// arriveUs: what the frame took to arrive, which the comma can't tell from the time its answer takes
  func infer(_ req: DecodedInferRequest, client: String?, arriveUs: Int) async throws -> (InferResponse, [String: [Float]]) {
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
    var frame: [String: Data] = [:]
    for meta in inputs { frame[meta.name] = try req.tensor(meta) }

    let session = self.session(for: sequenceId, start: start)
    let result = try session.step(frame, seq: seq, start: start,
                                  clearTurnDesire: params["clear_turn_desire"]?.bool == true)
    if params["sequence_end"]?.bool == true { sessions[sequenceId] = nil }

    let t1 = DispatchTime.now().uptimeNanoseconds
    let micros = (t1 - t0) / 1000
    if servingSince == nil || t1 - lastFrame >= Self.servingGapNs { servingSince = t1 }
    lastFrame = t1
    latencies.append(Double(micros) / 1000)
    if latencies.count > Self.latencyWindow { latencies.removeFirst(latencies.count - Self.latencyWindow) }
    status.requests += 1
    endStandBy()  // together with the next line: the app holds off macOS's own work for as long as either says so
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
        "arrive_us": .int(arriveUs),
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
