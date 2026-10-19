import Foundation

/// `GET /bamyanggang/v1/status`: what the server measures about itself, for remote dashboards
/// (the iPhone / CarPlay app). Counters are cumulative; a client derives rates from two snapshots
/// using `uptimeSeconds`, the server's own clock.
public struct ServerStatus: Codable, Sendable, Equatable {
  public static let path = "/bamyanggang/v1/status"

  /// e.g. "Cinque Terre Model v2", when the model bundle names itself
  public var modelName: String?
  public var modelCheckpoint: String
  public var backend: String
  /// model loaded and compiled
  public var ready: Bool
  public var uptimeSeconds: Double
  public var requests: Int
  public var errors: Int
  /// infer request / response bodies
  public var bytesIn: Int
  public var bytesOut: Int
  public var lastClient: String?
  public var secondsSinceLastRequest: Double?
  /// frames of driving history the current sequence has built up
  public var historyFrames: Int
  public var inferP50Ms: Double?
  public var inferP99Ms: Double?
  /// most recent inference times, oldest first
  public var recentLatencyMs: [Double]
  /// temperatures and throttling; nil where the server can't read them
  public var thermal: ThermalStatus?

  public init(modelName: String?, modelCheckpoint: String, backend: String, ready: Bool, uptimeSeconds: Double,
              requests: Int, errors: Int, bytesIn: Int, bytesOut: Int, lastClient: String?,
              secondsSinceLastRequest: Double?, historyFrames: Int, inferP50Ms: Double?, inferP99Ms: Double?,
              recentLatencyMs: [Double], thermal: ThermalStatus? = nil) {
    self.modelName = modelName
    self.modelCheckpoint = modelCheckpoint
    self.backend = backend
    self.ready = ready
    self.uptimeSeconds = uptimeSeconds
    self.requests = requests
    self.errors = errors
    self.bytesIn = bytesIn
    self.bytesOut = bytesOut
    self.lastClient = lastClient
    self.secondsSinceLastRequest = secondsSinceLastRequest
    self.historyFrames = historyFrames
    self.inferP50Ms = inferP50Ms
    self.inferP99Ms = inferP99Ms
    self.recentLatencyMs = recentLatencyMs
    self.thermal = thermal
  }

  enum CodingKeys: String, CodingKey {
    case modelName = "model_name", modelCheckpoint = "model_checkpoint", backend, ready
    case uptimeSeconds = "uptime_s", requests, errors, bytesIn = "bytes_in", bytesOut = "bytes_out"
    case lastClient = "last_client", secondsSinceLastRequest = "since_last_request_s", historyFrames = "history_frames"
    case inferP50Ms = "infer_p50_ms", inferP99Ms = "infer_p99_ms", recentLatencyMs = "recent_latency_ms", thermal
  }
}
