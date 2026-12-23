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
  /// Frames came in the last seconds: a model switch, which restarts the server, would end the drive's big model.
  private(set) var isDriving = false
  /// Why the last switch went back to the model before it.
  private(set) var switchFailure: String?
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
  /// The profile the server runs.
  private(set) var profile: ModelProfile? {
    didSet { UserDefaults.standard.set(profile?.id.uuidString, forKey: "modelProfile") }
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

  init(models: ModelStore) {
    let defaults = UserDefaults.standard
    defaults.register(defaults: ["port": 8000, "autoStart": true, "preventSleep": true])
    port = defaults.integer(forKey: "port")
    let saved = defaults.string(forKey: "modelProfile")
    profile = models.profiles.first { $0.id.uuidString == saved }
    autoStart = defaults.bool(forKey: "autoStart")
    preventSleep = defaults.bool(forKey: "preventSleep")
    // before profiles (v0.1.0) there was one folder: the setting, or a default place
    if profile == nil, let old = try? models.add(folder: defaults.string(forKey: "modelPath") ?? Self.oldModelPath) {
      defaults.removeObject(forKey: "modelPath")
      profile = old
      defaults.set(old.id.uuidString, forKey: "modelProfile")  // didSet doesn't run in init
    }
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

  private static let oldModelPath = URL.applicationSupportDirectory.appending(path: "Bamyanggang/big_driving").path

  /// Serves another model, restarting the server if it is up; if that fails, it goes back to the current one.
  func use(_ next: ModelProfile) {
    guard next != profile, !isDriving else { return }
    let current = profile, wasUp = isRunning
    switchFailure = nil
    profile = next
    if wasUp {
      stop()
      start(fallback: current)
    } else if state != .stopped {
      start()  // it had failed, e.g. for want of a model
    }
  }

  /// For a profile that is being removed.
  func forget(_ removed: ModelProfile) {
    guard removed == profile, !isRunning else { return }
    profile = nil
  }

  func start(fallback: ModelProfile? = nil) {
    guard !isRunning else { return }
    guard let profile, profile.isReady else {
      state = .failed(profile == nil ? "no model, add one in Settings › Model" : "the model's folder is gone, add it again in Settings › Model")
      return
    }
    state = .starting
    engine = nil
    status = EngineStatus()
    // a server that was stopped keeps its port and its model's memory until its task ends
    let previous = serverTask
    let port = port
    let modelDirectory = URL(fileURLWithPath: profile.path)
    var logger = Logger(label: "bamyanggang")
    logger.logLevel = .info
    serverTask = Task.detached { [weak self] in
      await previous?.value
      // Once cancelled the state is stop()'s, or the next start()'s, to set.
      let update = { @Sendable (change: @escaping @MainActor (ServerController) -> Void) in
        let cancelled = Task.isCancelled
        await MainActor.run { if !cancelled, let self { change(self) } }
      }
      do {
        try Task.checkCancellation()
        // ~760MB of weights; load off the main actor.
        let engine = try Engine(modelDirectory: modelDirectory)
        await update { $0.engine = engine }
        try await Server.run(engine: engine, host: "0.0.0.0", port: port, logger: logger) {
          await update { $0.state = .running }
        }
        await update { $0.state = .stopped }
      } catch {
        await update {
          $0.state = .failed("\(error)")
          if let fallback {
            $0.switchFailure = "\(profile.name) did not start, so the model before it is back: \(error)"
            $0.profile = fallback
            $0.start()
          }
        }
      }
      await update { $0.updateSleepAssertion() }
    }
    updateSleepAssertion()
  }

  func stop() {
    serverTask?.cancel()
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
        self.isDriving = self.state == .running && (self.status.lastRequest.map { Date().timeIntervalSince($0) < 5 } ?? false)
        tick += 1
        if tick % 10 == 0 { self.refreshAddresses() }  // hotspot / cable changes
      }
    }
  }

  private func updateSleepAssertion() {
    sleepAssertion.isHeld = preventSleep && isRunning
  }
}
