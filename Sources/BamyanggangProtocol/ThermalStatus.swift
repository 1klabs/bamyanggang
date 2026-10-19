import Foundation

/// macOS thermal pressure (`com.apple.system.thermalpressurelevel`). Above nominal the system is
/// slowing the CPU/GPU down to cool off, i.e. thermal throttling.
public enum ThermalPressure: String, Codable, Sendable, CaseIterable, Comparable {
  case nominal, moderate, heavy, trapping, sleeping

  public var isThrottling: Bool { self != .nominal }

  public static func < (a: Self, b: Self) -> Bool {
    allCases.firstIndex(of: a)! < allCases.firstIndex(of: b)!
  }
}

/// The server Mac's temperatures and throttling, in `ServerStatus.thermal`.
public struct ThermalStatus: Codable, Sendable, Equatable {
  /// SoC die sensors: mean and hottest (°C)
  public var socTempC: Double?
  public var socMaxTempC: Double?
  /// laptops only
  public var batteryTempC: Double?
  public var pressure: ThermalPressure
  /// most recent pressure changes, oldest first: when throttling started and stopped
  public var events: [ThermalEvent]

  public init(socTempC: Double?, socMaxTempC: Double?, batteryTempC: Double?, pressure: ThermalPressure,
              events: [ThermalEvent] = []) {
    self.socTempC = socTempC
    self.socMaxTempC = socMaxTempC
    self.batteryTempC = batteryTempC
    self.pressure = pressure
    self.events = events
  }

  enum CodingKeys: String, CodingKey {
    case socTempC = "soc_c", socMaxTempC = "soc_max_c", batteryTempC = "battery_c", pressure, events
  }
}

/// A thermal pressure change.
public struct ThermalEvent: Codable, Sendable, Equatable {
  /// on the server's clock, like `ServerStatus.uptimeSeconds`
  public var uptimeSeconds: Double
  /// the level entered
  public var pressure: ThermalPressure
  public var socMaxTempC: Double?
  /// how long the comma had been streaming frames without a break; nil when it wasn't
  public var servingSeconds: Double?

  public init(uptimeSeconds: Double, pressure: ThermalPressure, socMaxTempC: Double?, servingSeconds: Double?) {
    self.uptimeSeconds = uptimeSeconds
    self.pressure = pressure
    self.socMaxTempC = socMaxTempC
    self.servingSeconds = servingSeconds
  }

  enum CodingKeys: String, CodingKey {
    case uptimeSeconds = "uptime_s", pressure, socMaxTempC = "soc_max_c", servingSeconds = "serving_s"
  }
}
