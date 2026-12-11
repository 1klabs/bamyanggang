import Foundation

/// ServerStatus over Bluetooth LE: one readable GATT characteristic (attribute values are capped at
/// 512 bytes, so a compact little-endian encoding instead of the HTTP endpoint's JSON). Clients poll
/// it like the HTTP endpoint.
extension ServerStatus {
  public static let bluetoothService = "4F1D5B7A-0C55-4B8C-9E0D-8A7B6C5D4E01"
  public static let bluetoothStatus = "4F1D5B7A-0C55-4B8C-9E0D-8A7B6C5D4E02"
  public static let compactMaxBytes = 512
  static let compactVersion: UInt8 = 2  // 2: + thermal
  static let compactLatencies = 100
  static let compactThermalEvents = 4

  public enum CompactError: Error { case truncated, version(UInt8), outOfRange }

  public func compactEncoded() -> Data {
    var d = Data()
    func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    func put(_ v: Double) { put(v.bitPattern) }
    func put(_ v: Float) { put(v.bitPattern) }
    func put(_ s: String?, max: Int) {
      var bytes = Array((s ?? "").utf8.prefix(max))
      while String(bytes: bytes, encoding: .utf8) == nil { bytes.removeLast() }  // don't cut a character
      put(UInt8(bytes.count))
      d.append(contentsOf: bytes)
    }
    put(Self.compactVersion)
    var flags: UInt8 = ready ? 1 : 0
    if inferP50Ms != nil { flags |= 2 }
    if inferP99Ms != nil { flags |= 4 }
    if secondsSinceLastRequest != nil { flags |= 8 }
    put(flags)
    put(uptimeSeconds)
    put(UInt64(max(0, requests)))
    put(UInt32(clamping: errors))
    put(UInt64(max(0, bytesIn)))
    put(UInt64(max(0, bytesOut)))
    put(UInt32(clamping: historyFrames))
    put(Float(inferP50Ms ?? 0))
    put(Float(inferP99Ms ?? 0))
    put(Float(secondsSinceLastRequest ?? 0))
    put(modelName, max: 48)
    put(modelCheckpoint, max: 48)
    put(backend, max: 16)
    put(lastClient, max: 46)
    let latencies = recentLatencyMs.suffix(Self.compactLatencies)
    put(UInt8(latencies.count))
    for ms in latencies { put(UInt16(clamping: Int((ms * 100).rounded()))) }  // 0.01 ms
    func put(celsius: Double?) { put(celsius.map { UInt16(clamping: Int(($0 * 100).rounded())) } ?? .max) }  // 0.01 °C
    func put(level: ThermalPressure) { put(UInt8(ThermalPressure.allCases.firstIndex(of: level)!)) }
    put(UInt8(thermal == nil ? 0 : 1))
    if let thermal {
      put(level: thermal.pressure)
      put(celsius: thermal.socTempC)
      put(celsius: thermal.socMaxTempC)
      put(celsius: thermal.batteryTempC)
      let events = thermal.events.suffix(Self.compactThermalEvents)
      put(UInt8(events.count))
      for e in events {
        put(Float(e.uptimeSeconds))
        put(level: e.pressure)
        put(celsius: e.socMaxTempC)
        put(Float(e.servingSeconds ?? .nan))
      }
    }
    return d
  }

  public init(compact d: Data) throws {
    var i = d.startIndex
    func take<T: FixedWidthInteger>(_: T.Type) throws -> T {
      let n = MemoryLayout<T>.size
      guard d.endIndex - i >= n else { throw CompactError.truncated }
      var v: T = 0
      withUnsafeMutableBytes(of: &v) { $0.copyBytes(from: d[i..<i + n]) }
      i += n
      return T(littleEndian: v)
    }
    func string() throws -> String {
      let n = Int(try take(UInt8.self))
      guard d.endIndex - i >= n else { throw CompactError.truncated }
      defer { i += n }
      return String(decoding: d[i..<i + n], as: UTF8.self)
    }
    let version = try take(UInt8.self)
    guard version == 1 || version == Self.compactVersion else { throw CompactError.version(version) }
    let flags = try take(UInt8.self)
    let uptime = Double(bitPattern: try take(UInt64.self))
    // Int(UInt64) traps past Int.max: any nearby peripheral can advertise this service.
    func u64() throws -> Int {
      guard let n = Int(exactly: try take(UInt64.self)) else { throw CompactError.outOfRange }
      return n
    }
    let requests = try u64(), errors = Int(try take(UInt32.self))
    let bytesIn = try u64(), bytesOut = try u64()
    let history = Int(try take(UInt32.self))
    let p50 = Double(Float(bitPattern: try take(UInt32.self)))
    let p99 = Double(Float(bitPattern: try take(UInt32.self)))
    let since = Double(Float(bitPattern: try take(UInt32.self)))
    let name = try string(), checkpoint = try string(), backend = try string(), client = try string()
    let count = Int(try take(UInt8.self))
    var latencies: [Double] = []
    for _ in 0..<count { latencies.append(Double(try take(UInt16.self)) / 100) }
    func celsius() throws -> Double? {
      let v = try take(UInt16.self)
      return v == .max ? nil : Double(v) / 100
    }
    func level() throws -> ThermalPressure {
      ThermalPressure.allCases[min(Int(try take(UInt8.self)), ThermalPressure.allCases.count - 1)]
    }
    var thermal: ThermalStatus?
    if version >= 2, try take(UInt8.self) != 0 {
      let pressure = try level()
      let soc = try celsius(), socMax = try celsius(), battery = try celsius()
      var events: [ThermalEvent] = []
      for _ in 0..<Int(try take(UInt8.self)) {
        let at = Double(Float(bitPattern: try take(UInt32.self)))
        let entered = try level(), temp = try celsius()
        let serving = Double(Float(bitPattern: try take(UInt32.self)))
        events.append(ThermalEvent(uptimeSeconds: at, pressure: entered, socMaxTempC: temp,
                                   servingSeconds: serving.isNaN ? nil : serving))
      }
      thermal = ThermalStatus(socTempC: soc, socMaxTempC: socMax, batteryTempC: battery, pressure: pressure, events: events)
    }
    self.init(modelName: name.isEmpty ? nil : name, modelCheckpoint: checkpoint, backend: backend, ready: flags & 1 != 0,
              uptimeSeconds: uptime, requests: requests, errors: errors, bytesIn: bytesIn, bytesOut: bytesOut,
              lastClient: client.isEmpty ? nil : client, secondsSinceLastRequest: flags & 8 != 0 ? since : nil,
              historyFrames: history, inferP50Ms: flags & 2 != 0 ? p50 : nil, inferP99Ms: flags & 4 != 0 ? p99 : nil,
              recentLatencyMs: latencies, thermal: thermal)
  }
}
