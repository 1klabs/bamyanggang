import Foundation
import IOKit.ps
import IOKit.pwr_mgt

/// Keeps the Mac from idle-sleeping while the server is up. Closing the lid still sleeps it: that takes `LidHold`.
final class SleepAssertion {
  private let reason: String
  private var id: IOPMAssertionID = 0

  init(reason: String) {
    self.reason = reason
  }

  deinit {
    if id != 0 { IOPMAssertionRelease(id) }
  }

  var isHeld: Bool {
    get { id != 0 }
    set {
      if newValue, id == 0 {
        IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleSystemSleep as CFString,
                                    IOPMAssertionLevel(kIOPMAssertionLevelOn), reason as CFString, &id)
      } else if !newValue, id != 0 {
        IOPMAssertionRelease(id)
        id = 0
      }
    }
  }
}

/// Tells macOS that the Mac is in use. On external power, when nobody has used it for five minutes, as with the lid closed in a car, macOS analyzes
/// photos and videos on the Neural Engine, in jobs of about 150 ms that a frame has to wait for. While the Mac is in use none of that starts,
/// and what runs is suspended within seconds.
final class InUse {
  private var id: IOPMAssertionID = 0
  private var declared: ContinuousClock.Instant?

  /// To be repeated while it should last: it counts for some minutes, less with a short display sleep.
  func declare(_ reason: String) {
    if let declared, .now - declared < .seconds(30) { return }
    if IOPMAssertionDeclareUserActivity(reason as CFString, kIOPMUserActiveLocal, &id) == kIOReturnSuccess { declared = .now }
  }

  func end() {
    if id != 0 { IOPMAssertionRelease(id) }
    (id, declared) = (0, nil)
  }
}

/// What the Mac runs on.
struct PowerSource {
  var isExternal = true
  /// 0 to 1; nil without a battery
  var battery: Double?
  /// Close to its end: macOS doesn't put a Mac to sleep that is kept awake, it runs out.
  var isLow: Bool { !isExternal && (battery ?? 1) <= 0.1 }
  /// The last moment for macOS to put it to sleep. `pmset disablesleep` is kept on disk and would outlive a battery that runs out.
  var isEmpty: Bool { !isExternal && (battery ?? 1) <= 0.03 }

  static var current: PowerSource {
    var now = PowerSource()
    guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(), let list = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef] else { return now }
    now.isExternal = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String? == kIOPMACPowerKey
    for source in list {
      guard let d = IOPSGetPowerSourceDescription(info, source)?.takeUnretainedValue() as? [String: Any],
            let left = d[kIOPSCurrentCapacityKey] as? Double, let full = d[kIOPSMaxCapacityKey] as? Double, full > 0 else { continue }
      now.battery = left / full
    }
    return now
  }
}

/// Keeps a closed lid from putting the Mac to sleep, with `pmset disablesleep`, which takes an administrator. The kernel has a switch that takes none
/// (kPMSetClamshellSleepState), but macOS clears it about a second after a charger is plugged in, and a closed Mac would sleep right then.
/// So one password starts a loop that runs as root for as long as this app does, and that has sleep disabled while the file `flag` exists.
@MainActor
@Observable
final class LidHold {
  private static let flag = ModelStore.directory.deletingLastPathComponent().appending(path: "awake-with-lid-closed")
  private(set) var isAsking = false
  /// The loop's process; 0, for which `kill` finds this one, if it didn't say.
  @ObservationIgnored private var loop: pid_t?
  @ObservationIgnored private(set) var isHeld = false
  @ObservationIgnored private var letGo: SuspendingClock.Instant?

  /// Whether the Mac is set not to sleep at all, by this app or by anyone.
  static var isSleepDisabled: Bool {
    let root = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOPMrootDomain"))
    defer { IOObjectRelease(root) }
    return IORegistryEntryCreateCFProperty(root, "SleepDisabled" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? Bool ?? false
  }

  /// Sleep is disabled, and not for this app now: by someone's own `pmset`, or since the Mac went down with it. The loop needs a moment to let go.
  var isStuck: Bool { Self.isSleepDisabled && !isHeld && letGo.map { .now - $0 > .seconds(5) } ?? true }

  /// `on` starts the loop, which takes the password; `held` has sleep disabled. `off` is called if the password isn't given, or if the loop is gone:
  /// the switch then says so, and can be turned on again.
  func set(on: Bool, held: Bool, off: @escaping @MainActor () -> Void) {
    if isHeld, !held { letGo = .now }
    isHeld = held
    if !held {
      try? FileManager.default.removeItem(at: Self.flag)
    } else if !FileManager.default.fileExists(atPath: Self.flag.path) {
      try? FileManager.default.createDirectory(at: Self.flag.deletingLastPathComponent(), withIntermediateDirectories: true)
      FileManager.default.createFile(atPath: Self.flag.path, contents: nil)
    }
    guard on, !isAsking else { return }
    if let loop {
      if kill(loop, 0) != 0, errno == ESRCH { (self.loop, isHeld) = (nil, false); off() }
      return
    }
    isAsking = true
    Self.asAdministrator(Self.command(pid: getpid(), flag: Self.flag.path), String(app: "Bamyanggang keeps this Mac awake with its lid closed while the server runs.")) { said in
      self.isAsking = false
      self.loop = said.map { pid_t($0) ?? 0 }
      if self.loop == nil { off() }
    }
  }

  /// For `isStuck`.
  func letSleep(then done: @escaping @MainActor () -> Void) {
    guard !isAsking else { return }
    isAsking = true
    Self.asAdministrator("/usr/bin/pmset -a disablesleep 0", String(app: "Bamyanggang lets this Mac sleep again.")) { _ in
      self.isAsking = false
      done()
    }
  }

  /// Runs `command` as root, after macOS has asked for a password. What it prints, or nil if it didn't run.
  private static func asAdministrator(_ command: String, _ prompt: String, then done: @escaping @MainActor (String?) -> Void) {
    let ask = Process(), output = Pipe()
    ask.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
    ask.arguments = ["-e", "on run argv", "-e", "do shell script (item 1 of argv) with prompt (item 2 of argv) with administrator privileges", "-e", "end run", command, prompt]
    ask.standardOutput = output
    ask.terminationHandler = { ended in
      let said = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
      let worked = ended.terminationStatus == 0
      Task { @MainActor in done(worked ? said : nil) }
    }
    do { try ask.run() } catch { done(nil) }
  }

  /// The loop, as one line for a shell, which prints the loop's process ID. It ends with the process `pid`, however that ends, and lets the Mac sleep
  /// again if `flag` had been there. Another process with the same ID has another start time; read in UTC, as the Mac's time zone changes on the road.
  nonisolated static func command(pid: Int32, flag: String, pmset: String = "/usr/bin/pmset") -> String {
    func quoted(_ s: String) -> String { "'" + s.replacingOccurrences(of: "'", with: #"'\''"#) + "'" }
    let loop = """
      app=; on=; off() { [ -z "$on" ] || \(pmset) -a disablesleep 0; on=; }; trap off EXIT; trap exit TERM INT HUP; \
      while kill -0 \(pid) 2> /dev/null; do \
      born=$(TZ=UTC LC_ALL=C /bin/ps -o lstart= -p \(pid)); [ -n "$app" ] || app=$born; [ -z "$born" ] || [ "$born" = "$app" ] || break; \
      if [ -e \(quoted(flag)) ]; then on=1; \(pmset) -g | /usr/bin/grep -q 'SleepDisabled[[:space:]]*1' || \(pmset) -a disablesleep 1; else off; fi; \
      /bin/sleep 2 & wait; done
      """
    return "/bin/sh -c \(quoted(loop)) > /dev/null 2>&1 & echo $!"
  }
}
