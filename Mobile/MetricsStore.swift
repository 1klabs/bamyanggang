import BamyanggangProtocol
import Foundation
import Observation

/// Polls the Bamyanggang server's status once a second for the phone and CarPlay screens.
/// Everything shown is what the server measures about itself; rates come from two snapshots on
/// the server's own clock.
@MainActor @Observable
final class MetricsStore {
  static let shared = MetricsStore()
  static let historyLength = 120
  /// temperatures change slowly: 10 minutes
  static let thermalHistoryLength = 600
  static let defaultPort = 8000

  enum Connection: Equatable {
    case notConfigured, connecting, connected, failed(String)
  }

  enum Transport: String, CaseIterable, Identifiable {
    case network, bluetooth
    var id: Self { self }
  }

  struct Bandwidth: Equatable {
    var mbpsIn: Double
    var mbpsOut: Double
  }

  /// how to reach the Mac running Bamyanggang: over the network (`server`), or Bluetooth LE nearby
  var transport: Transport {
    didSet {
      UserDefaults.standard.set(transport.rawValue, forKey: "transport")
      restart()
    }
  }
  /// host or host:port of the Mac running Bamyanggang
  var server: String {
    didSet {
      UserDefaults.standard.set(server, forKey: "server")
      restart()
    }
  }
  let bluetooth = BluetoothClient()
  private(set) var connection: Connection = .notConfigured
  private(set) var status: ServerStatus?
  private(set) var rateHz: Double?
  private(set) var bandwidth: Bandwidth?
  private(set) var bandwidthHistory: [Bandwidth] = []
  /// one reading per poll, oldest first
  private(set) var thermalHistory: [ThermalStatus] = []

  private var previous: ServerStatus?
  private var task: Task<Void, Never>?
  private var screens = 0  // phone and CarPlay; poll while either is showing

  init() {
    server = UserDefaults.standard.string(forKey: "server") ?? ""
    transport = Transport(rawValue: UserDefaults.standard.string(forKey: "transport") ?? "") ?? .network
  }

  func start() {
    screens += 1
    if screens == 1 { restart() }
  }

  func stop() {
    screens = max(0, screens - 1)
    if screens == 0 {
      task?.cancel()
      task = nil
      bluetooth.disconnect()
    }
  }

  static func statusURL(_ server: String) -> URL? {
    var target = server.trimmingCharacters(in: .whitespaces)
    if let scheme = target.range(of: "://") { target = String(target[scheme.upperBound...]) }
    target = target.split(separator: "/").first.map(String.init) ?? ""
    guard !target.isEmpty else { return nil }
    var host = target, port = defaultPort
    if target.hasPrefix("[") {  // [v6]:port
      let parts = target.dropFirst().split(separator: "]", maxSplits: 1)
      host = "[\(parts.first ?? "")]"
      if parts.count > 1, let p = Int(parts[1].drop { $0 == ":" }) { port = p }
    } else if target.filter({ $0 == ":" }).count == 1 {
      let parts = target.split(separator: ":")
      host = String(parts[0])
      if parts.count > 1, let p = Int(parts[1]) { port = p }
    } else if target.contains(":") {
      host = "[\(target)]"  // bare IPv6
    }
    return URL(string: "http://\(host):\(port)\(ServerStatus.path)")
  }

  private func restart() {
    task?.cancel()
    task = nil
    previous = nil
    status = nil
    rateHz = nil
    bandwidth = nil
    bandwidthHistory = []
    thermalHistory = []
    bluetooth.disconnect()
    guard screens > 0 else { return }
    if transport == .bluetooth {
      connection = .connecting
      task = Task { [weak self] in
        while !Task.isCancelled {
          await self?.pollBluetooth()
          try? await Task.sleep(for: .seconds(1))
        }
      }
      return
    }
    guard let url = Self.statusURL(server) else {
      connection = .notConfigured
      return
    }
    connection = .connecting
    let session = URLSession(configuration: .ephemeral)
    task = Task { [weak self] in
      while !Task.isCancelled {
        await self?.poll(url, session)
        try? await Task.sleep(for: .seconds(1))
      }
    }
  }

  private func poll(_ url: URL, _ session: URLSession) async {
    do {
      let (data, response) = try await session.data(for: URLRequest(url: url, timeoutInterval: 2))
      guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
      let decoded = try JSONDecoder().decode(ServerStatus.self, from: data)
      guard !Task.isCancelled else { return }
      update(decoded)
    } catch {
      guard !Task.isCancelled else { return }
      connection = .failed(error.localizedDescription)
      previous = nil
    }
  }

  private func pollBluetooth() async {
    do {
      let decoded = try ServerStatus(compact: try await bluetooth.readStatus())
      guard !Task.isCancelled else { return }
      update(decoded)
    } catch {
      guard !Task.isCancelled else { return }
      connection = .failed(error.localizedDescription)
      previous = nil
    }
  }

  private func update(_ s: ServerStatus) {
    if let p = previous, s.uptimeSeconds > p.uptimeSeconds, s.requests >= p.requests {
      let dt = s.uptimeSeconds - p.uptimeSeconds
      let rate = Double(s.requests - p.requests) / dt
      let bw = Bandwidth(mbpsIn: Double(s.bytesIn - p.bytesIn) * 8 / dt / 1e6,
                         mbpsOut: Double(s.bytesOut - p.bytesOut) * 8 / dt / 1e6)
      rateHz = rate
      bandwidth = bw
      bandwidthHistory = Array((bandwidthHistory + [bw]).suffix(Self.historyLength))
    } else if previous != nil {  // the server restarted
      bandwidthHistory = []
      thermalHistory = []
    }
    if let t = s.thermal { thermalHistory = Array((thermalHistory + [t]).suffix(Self.thermalHistoryLength)) }
    previous = s
    status = s
    connection = .connected
  }

  /// One line for the state, e.g. "Serving", "Waiting for comma", "Not connected".
  var summary: String {
    switch connection {
    case .notConfigured: return String(localized: "Set the server in Settings")
    case .connecting: return String(localized: "Connecting…")
    case .failed: return String(localized: "Not connected")
    case .connected:
      guard let status else { return String(localized: "Connecting…") }
      if !status.ready { return String(localized: "Loading model") }
      if let since = status.secondsSinceLastRequest, since < 2 { return String(localized: "Serving") }
      return String(localized: "Waiting for comma")
    }
  }
}
