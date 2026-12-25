import Darwin
import notify
import Foundation
import BamyanggangProtocol

/// One reading of the Mac's temperature sensors and thermal pressure.
public struct ThermalReading: Sendable, Equatable {
  /// SoC die sensors: mean and hottest (°C)
  public var socTempC: Double?
  public var socMaxTempC: Double?
  /// laptops only
  public var batteryTempC: Double?
  public var pressure: ThermalPressure
}

/// Reads the SoC's temperature sensors through IOHIDEventSystem (what `powermetrics`-free tools
/// like Stats use; no root needed) and the system's thermal pressure level. Not thread safe:
/// one per sampling loop.
public final class ThermalSensors {
  private typealias CreateClient = @convention(c) (CFAllocator?) -> Unmanaged<AnyObject>?
  private typealias SetMatching = @convention(c) (AnyObject, CFDictionary) -> Int32
  private typealias CopyServices = @convention(c) (AnyObject) -> Unmanaged<CFArray>?
  private typealias CopyProperty = @convention(c) (AnyObject, CFString) -> Unmanaged<AnyObject>?
  private typealias CopyEvent = @convention(c) (AnyObject, Int64, Int32, Int64) -> Unmanaged<AnyObject>?
  private typealias FloatValue = @convention(c) (AnyObject, Int32) -> Double

  private static let temperatureEvent: Int64 = 15  // kIOHIDEventTypeTemperature
  private static let temperatureLevel: Int32 = 15 << 16  // kIOHIDEventFieldTemperatureLevel

  private let copyEvent: CopyEvent?
  private let floatValue: FloatValue?
  /// the services read through it; it has to outlive them
  private var client: AnyObject?
  /// SoC die sensors ("PMU tdie3", "PMU2 tdie1", ...) and the battery's
  private var soc: [AnyObject] = []
  private var battery: [AnyObject] = []
  private var pressureToken: Int32 = 0
  private var hasPressure = false

  public init() {
    let iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW)
    func symbol<T>(_ name: String, _: T.Type) -> T? { dlsym(iokit, name).map { unsafeBitCast($0, to: T.self) } }
    copyEvent = symbol("IOHIDServiceClientCopyEvent", CopyEvent.self)
    floatValue = symbol("IOHIDEventGetFloatValue", FloatValue.self)
    hasPressure = notify_register_check("com.apple.system.thermalpressurelevel", &pressureToken) == NOTIFY_STATUS_OK
    guard let create = symbol("IOHIDEventSystemClientCreate", CreateClient.self),
          let setMatching = symbol("IOHIDEventSystemClientSetMatching", SetMatching.self),
          let copyServices = symbol("IOHIDEventSystemClientCopyServices", CopyServices.self),
          let copyProperty = symbol("IOHIDServiceClientCopyProperty", CopyProperty.self),
          let client = create(kCFAllocatorDefault)?.takeRetainedValue() else { return }
    self.client = client
    // Apple vendor page, temperature sensor usage
    _ = setMatching(client, ["PrimaryUsagePage": 0xff00, "PrimaryUsage": 5] as CFDictionary)
    let services = (copyServices(client)?.takeRetainedValue() as? [AnyObject]) ?? []
    for service in services {
      let name = (copyProperty(service, "Product" as CFString)?.takeRetainedValue() as? String) ?? ""
      if name.contains("tdie") { soc.append(service) } else if name.contains("battery") { battery.append(service) }
    }
  }

  public func read() -> ThermalReading {
    let socTemps = soc.compactMap(temperature)
    let batteryTemps = battery.compactMap(temperature)
    return ThermalReading(
      socTempC: socTemps.isEmpty ? nil : socTemps.reduce(0, +) / Double(socTemps.count),
      socMaxTempC: socTemps.max(),
      batteryTempC: batteryTemps.isEmpty ? nil : batteryTemps.reduce(0, +) / Double(batteryTemps.count),
      pressure: pressure())
  }

  private func temperature(_ service: AnyObject) -> Double? {
    guard let copyEvent, let floatValue,
          let event = copyEvent(service, Self.temperatureEvent, 0, 0)?.takeRetainedValue() else { return nil }
    let c = floatValue(event, Self.temperatureLevel)
    return (1...150).contains(c) ? c : nil  // unused sensors read 0 or negative
  }

  /// `kOSThermalNotificationPressureLevelName`: 0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping
  private func pressure() -> ThermalPressure {
    var level: UInt64 = 0
    guard hasPressure, notify_get_state(pressureToken, &level) == NOTIFY_STATUS_OK else { return .nominal }
    let levels = ThermalPressure.allCases
    return levels[min(Int(level), levels.count - 1)]
  }
}

/// Appends one CSV row per second while the comma is streaming or about to (and on every thermal pressure
/// change) to ~/Library/Logs/Bamyanggang/thermal-<date>.csv, so when throttling sets in during a
/// drive, and what it does to inference time, can be read back afterwards.
struct ThermalLog {
  static let directory = FileManager.default.homeDirectoryForCurrentUser.appending(path: "Library/Logs/Bamyanggang")
  static let header = "time,uptime_s,pressure,soc_c,soc_max_c,battery_c,frames,infer_mean_ms,infer_max_ms,serving_s,"
    + "arrive_mean_ms,arrive_max_ms,server_max_ms,low_power,standby_max_ms\n"

  private let day = Date.ISO8601FormatStyle(timeZone: .current).year().month().day()
  private let time = Date.ISO8601FormatStyle(timeZone: .current)

  func append(_ row: ThermalRow) {
    let url = Self.file(row.date.formatted(day), in: Self.directory)
    func f(_ v: Double?, _ spec: String = "%.1f") -> String { v.map { String(format: spec, $0) } ?? "" }
    let r = row.reading
    let line = [row.date.formatted(time), f(row.uptimeSeconds), r.pressure.rawValue, f(r.socTempC), f(r.socMaxTempC),
                f(r.batteryTempC), "\(row.frames)", f(row.inferMeanMs, "%.2f"), f(row.inferMaxMs, "%.2f"),
                f(row.servingSeconds, "%.0f"), f(row.arriveMeanMs, "%.2f"), f(row.arriveMaxMs, "%.2f"), f(row.serverMaxMs, "%.2f"),
                row.lowPower ? "1" : "0", f(row.standByMaxMs, "%.2f")].joined(separator: ",") + "\n"
    do {
      if !FileManager.default.fileExists(atPath: url.path) {
        try FileManager.default.createDirectory(at: Self.directory, withIntermediateDirectories: true)
        try Data((Self.header + line).utf8).write(to: url)
        return
      }
      let handle = try FileHandle(forWritingTo: url)
      defer { try? handle.close() }
      try handle.seekToEnd()
      try handle.write(contentsOf: Data(line.utf8))
    } catch {}  // a full disk shouldn't stop serving
  }

  /// The day's file, or a second one if an older version of the app has begun it with other columns.
  static func file(_ day: String, in directory: URL) -> URL {
    let url = directory.appending(path: "thermal-\(day).csv")
    guard let handle = try? FileHandle(forReadingFrom: url) else { return url }
    defer { try? handle.close() }
    return (try? handle.read(upToCount: header.utf8.count)) == Data(header.utf8) ? url : directory.appending(path: "thermal-\(day)-2.csv")
  }
}

struct ThermalRow: Sendable {
  var date: Date
  var uptimeSeconds: Double
  var reading: ThermalReading
  /// frames inferred since the previous row, and their inference times
  var frames: Int
  var inferMeanMs: Double?
  var inferMaxMs: Double?
  var servingSeconds: Double?
  /// from a frame's first bytes to its last, and to its answer: what the cable and the comma's sending take, and this Mac in all
  var arriveMeanMs: Double?
  var arriveMaxMs: Double?
  var serverMaxMs: Double?
  /// Low Power Mode, which slows the chip down
  var lowPower = false
  /// the slowest step on zeros while a first frame was awaited (see `Engine.standBy`)
  var standByMaxMs: Double?
}
