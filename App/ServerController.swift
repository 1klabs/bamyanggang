import Foundation
import Logging
import Observation
import SwiftUI
import BamyanggangCore
import BamyanggangProtocol
import BamyanggangServer

@MainActor
@Observable
final class ServerController {
  enum State: Equatable {
    case stopped
    case starting
    case running
    case failed(String)
  }

  private(set) var state: State = .stopped
  private(set) var status = EngineStatus()
  private(set) var addresses: [LocalAddress] = []
  /// Requests per second, smoothed.
  private(set) var requestRate: Double = 0
  private var lastRequestCount = 0
  /// Mbit/s of infer bodies, received / sent, smoothed like the request rate
  private(set) var mbpsIn: Double = 0
  private(set) var mbpsOut: Double = 0
  private var lastBytes = (in: 0, out: 0)
  /// one sample per poll (0.5s), oldest first, for the bandwidth chart
  private(set) var recentMbps: [(in: Double, out: Double)] = []
  let device = MLXRuntime.deviceDescription

  var port: Int {
    didSet { UserDefaults.standard.set(port, forKey: "port") }
  }
  var autoStart: Bool {
    didSet { UserDefaults.standard.set(autoStart, forKey: "autoStart") }
  }
  var modelPath: String {
    didSet { UserDefaults.standard.set(modelPath, forKey: "modelPath") }
  }
  var preventSleep: Bool {
    didSet {
      UserDefaults.standard.set(preventSleep, forKey: "preventSleep")
      updateSleepAssertion()
    }
  }

  private var serverTask: Task<Void, Never>?
  private var pollTask: Task<Void, Never>?
  private var engine: Engine?
  private let sleepAssertion = SleepAssertion(reason: "bamyanggang is serving the driving model")
  private let bluetooth = BluetoothPublisher()

  init() {
    let defaults = UserDefaults.standard
    defaults.register(defaults: ["port": 8000, "autoStart": true, "preventSleep": true,
                                 "modelPath": Self.defaultModelPath])
    port = defaults.integer(forKey: "port")
    modelPath = defaults.string(forKey: "modelPath") ?? Self.defaultModelPath
    autoStart = defaults.bool(forKey: "autoStart")
    preventSleep = defaults.bool(forKey: "preventSleep")
    refreshAddresses()
    bluetooth.start()
    startPolling()
    if autoStart { start() }
  }

  var isRunning: Bool { state == .running || state == .starting }

  /// Has the comma talked to us in the last second?
  var isServing: Bool {
    state == .running && (status.lastRequest.map { Date().timeIntervalSince($0) < 1 } ?? false)
  }

  var stateDescription: String {
    switch state {
    case .stopped: "Stopped"
    case .starting: "Starting…"
    case .running:
      if let last = status.lastRequest, Date().timeIntervalSince(last) < 1 {
        "Serving"
      } else {
        "Waiting for comma"
      }
    case .failed(let msg): "Failed: \(msg)"
    }
  }

  var menuBarSymbol: String {
    switch state {
    case .running: "steeringwheel"
    case .starting: "steeringwheel.slash"
    case .stopped: "moon.zzz"
    case .failed: "steeringwheel.exclamationmark"
    }
  }

  func toggle() {
    isRunning ? stop() : start()
  }

  static let defaultModelPath = URL.applicationSupportDirectory.appending(path: "Bamyanggang/big_driving").path

  func start() {
    guard !isRunning else { return }
    state = .starting
    let port = port
    let modelDirectory = URL(fileURLWithPath: modelPath)
    var logger = Logger(label: "bamyanggang")
    logger.logLevel = .info
    serverTask = Task.detached { [weak self] in
      do {
        // ~760MB of weights; load off the main actor.
        let engine = try Engine(modelDirectory: modelDirectory)
        await MainActor.run { self?.engine = engine }
        try await Server.run(engine: engine, host: "0.0.0.0", port: port, logger: logger) {
          await MainActor.run { self?.state = .running }
        }
        await MainActor.run { self?.state = .stopped }
      } catch is CancellationError {
        await MainActor.run { self?.state = .stopped }
      } catch {
        await MainActor.run { self?.state = .failed("\(error)") }
      }
      await MainActor.run { self?.updateSleepAssertion() }
    }
    updateSleepAssertion()
  }

  func stop() {
    serverTask?.cancel()
    serverTask = nil
    state = .stopped
    updateSleepAssertion()
  }

  func refreshAddresses() {
    addresses = NetworkInfo.localIPv4()
  }

  private func startPolling() {
    pollTask = Task { [weak self] in
      var tick = 0
      var last = ContinuousClock.now
      while !Task.isCancelled {
        try? await Task.sleep(for: .milliseconds(500))
        guard let self else { return }
        let now = ContinuousClock.now
        let elapsed = max(0.001, Double((now - last).components.attoseconds) / 1e18 + Double((now - last).components.seconds))
        last = now
        if let engine = self.engine {
          let snapshot = await engine.snapshot()
          let instant = Double(max(0, snapshot.requests - self.lastRequestCount)) / elapsed
          self.lastRequestCount = snapshot.requests
          self.requestRate = self.requestRate * 0.6 + instant * 0.4
          let mbps = { (now: Int, last: Int) in Double(max(0, now - last)) * 8 / elapsed / 1e6 }
          self.mbpsIn = self.mbpsIn * 0.6 + mbps(snapshot.bytesIn, self.lastBytes.in) * 0.4
          self.mbpsOut = self.mbpsOut * 0.6 + mbps(snapshot.bytesOut, self.lastBytes.out) * 0.4
          self.lastBytes = (snapshot.bytesIn, snapshot.bytesOut)
          self.recentMbps = (self.recentMbps + [(self.mbpsIn, self.mbpsOut)]).suffix(120)
          if snapshot != self.status { self.status = snapshot }
          self.bluetooth.value = await engine.serverStatus().compactEncoded()
        }
        tick += 1
        if tick % 10 == 0 { self.refreshAddresses() }  // hotspot / cable changes
      }
    }
  }

  private func updateSleepAssertion() {
    sleepAssertion.isHeld = preventSleep && isRunning
  }
}
