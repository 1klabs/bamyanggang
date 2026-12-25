import Charts
import SwiftUI
import BamyanggangProtocol
import BamyanggangServer

struct DashboardView: View {
  let server: ServerController

  var body: some View {
    VStack(spacing: 0) {
      SummaryBar(server: server)
      Divider()
      VStack(alignment: .leading, spacing: 20) {
        HStack(spacing: 16) {
          GroupBox {
            LatencyChart(samples: server.status.recentLatencyMs)
              .frame(height: 170)
              .padding(6)
          } label: {
            Text("Inference Latency")
          }
          GroupBox {
            BandwidthChart(samples: server.recentMbps)
              .frame(height: 170)
              .padding(6)
          } label: {
            Text("Bandwidth")
          }
          GroupBox {
            TemperatureChart(samples: server.status.recentThermal)
              .frame(height: 170)
              .padding(6)
          } label: {
            Text("Temperature")
          }
        }

        HStack(alignment: .top, spacing: 24) {
          AddressList(server: server)
          SessionInfo(server: server)
            .frame(width: 260)
        }
      }
      .padding(20)
      Spacer(minLength: 0)
    }
    .navigationTitle("Bamyanggang")
    .navigationSubtitle(server.stateDescription)
    .toolbar {
      ToolbarItem(placement: .primaryAction) {
        Button {
          server.toggle()
        } label: {
          Label(server.isRunning ? "Stop" : "Start", systemImage: server.isRunning ? "stop.fill" : "play.fill")
        }
        .help(server.isRunning ? "Stop the server" : "Start the server")
      }
      ToolbarItem(placement: .primaryAction) {
        SettingsLink {
          Label("Settings", systemImage: "gearshape")
        }
        .help("Settings")
      }
    }
  }
}

// MARK: - Summary

/// Activity Monitor style figures across the top.
private struct SummaryBar: View {
  let server: ServerController

  var body: some View {
    HStack(spacing: 0) {
      figure("Status", status, color: statusColor)
      Divider()
      figure("p50", ms(server.status.inferP50Ms))
      Divider()
      figure("p99", ms(server.status.inferP99Ms))
      Divider()
      figure("Rate", server.isServing ? String(format: "%.1f Hz", server.requestRate) : "—")
      Divider()
      figure("Frames", server.status.requests.formatted())
      Divider()
      figure("Errors", "\(server.status.errors)", color: server.status.errors > 0 ? .red : nil)
      Divider()
      figure("SoC", thermal?.socTempC.map { String(format: "%.0f °C", $0) } ?? "—",
             color: thermal.flatMap { $0.pressure.color })
        .help(thermal.map { "Thermal pressure: \($0.pressure.rawValue)" } ?? "")
    }
    .frame(height: 58)
    .background(.bar)
  }

  private var thermal: ThermalReading? { server.status.recentThermal.last }

  private var status: String {
    switch server.state {
    case .stopped: "Stopped"
    case .starting: "Starting"
    case .failed: "Failed"
    case .running:
      server.isServing ? "Serving" : "Idle"
    }
  }

  private var statusColor: Color? {
    switch server.state {
    case .running where server.isServing: .green
    case .failed: .red
    default: nil
    }
  }

  private func figure(_ title: LocalizedStringKey, _ value: String, color: Color? = nil) -> some View {
    VStack(spacing: 2) {
      Text(title).font(.caption).foregroundStyle(.secondary)
      Text(value)
        .font(.title3.weight(.medium))
        .monospacedDigit()
        .foregroundStyle(color ?? .primary)
        .contentTransition(.numericText())
    }
    .frame(maxWidth: .infinity)
  }

  private func ms(_ v: Double?) -> String { v.map { String(format: "%.1f ms", $0) } ?? "—" }
}

// MARK: - Chart

private struct LatencyChart: View {
  let samples: [Double]

  var body: some View {
    Chart {
      ForEach(Array(samples.enumerated()), id: \.offset) { i, v in
        LineMark(x: .value("Frame", i), y: .value("Latency (ms)", v))
          .foregroundStyle(Color.accentColor)
      }
    }
    .chartXScale(domain: 0...max(119, samples.count - 1))
    .chartYScale(domain: 0...max(10, (samples.max() ?? 0) * 1.1))
    .chartXAxis(.hidden)
    .chartYAxis {
      AxisMarks(position: .trailing, values: .automatic(desiredCount: 4)) { value in
        AxisGridLine()
        AxisValueLabel { if let v = value.as(Double.self) { Text("\(Int(v)) ms") } }
      }
    }
    .overlay {
      if samples.isEmpty {
        Text("No frames yet").foregroundStyle(.secondary)
      }
    }
  }
}

private struct BandwidthChart: View {
  let samples: [(in: Double, out: Double)]

  var body: some View {
    Chart {
      ForEach(Array(samples.enumerated()), id: \.offset) { i, s in
        LineMark(x: .value("Time", i), y: .value("Mbps", s.in), series: .value("Direction", "Received"))
          .foregroundStyle(by: .value("Direction", "Received"))
        LineMark(x: .value("Time", i), y: .value("Mbps", s.out), series: .value("Direction", "Sent"))
          .foregroundStyle(by: .value("Direction", "Sent"))
      }
    }
    .chartForegroundStyleScale(["Received": Color.accentColor, "Sent": Color.secondary])
    .chartLegend(position: .top, alignment: .leading)
    .chartXScale(domain: 0...max(119, samples.count - 1))
    .chartYScale(domain: 0...max(1, (samples.map { max($0.in, $0.out) }.max() ?? 0) * 1.1))
    .chartXAxis(.hidden)
    .chartYAxis {
      AxisMarks(position: .trailing, values: .automatic(desiredCount: 4)) { value in
        AxisGridLine()
        AxisValueLabel { if let v = value.as(Double.self) { Text("\(Int(v)) Mbps") } }
      }
    }
  }
}

/// SoC mean and hottest sensor over the last 10 minutes; seconds the Mac was throttling shaded.
private struct TemperatureChart: View {
  let samples: [ThermalReading]

  var body: some View {
    Chart {
      ForEach(Array(samples.enumerated()), id: \.offset) { i, r in
        if r.pressure.isThrottling {
          RectangleMark(xStart: .value("Second", i), xEnd: .value("Second", i + 1))
            .foregroundStyle(r.pressure.color ?? .orange)
            .opacity(0.2)
        }
        if let c = r.socMaxTempC {
          LineMark(x: .value("Second", i), y: .value("°C", c), series: .value("Sensor", "Hottest"))
            .foregroundStyle(by: .value("Sensor", "Hottest"))
        }
        if let c = r.socTempC {
          LineMark(x: .value("Second", i), y: .value("°C", c), series: .value("Sensor", "Mean"))
            .foregroundStyle(by: .value("Sensor", "Mean"))
        }
      }
    }
    .chartForegroundStyleScale(["Hottest": Color.orange, "Mean": Color.accentColor])
    .chartLegend(position: .top, alignment: .leading)
    .chartXScale(domain: 0...max(599, samples.count - 1))
    .chartYScale(domain: 20...max(100, (samples.compactMap(\.socMaxTempC).max() ?? 0) + 5))
    .chartXAxis(.hidden)
    .chartYAxis {
      AxisMarks(position: .trailing, values: .automatic(desiredCount: 4)) { value in
        AxisGridLine()
        AxisValueLabel { if let v = value.as(Double.self) { Text("\(Int(v)) °C") } }
      }
    }
    .overlay {
      if samples.isEmpty {
        Text("No readings yet").foregroundStyle(.secondary)
      }
    }
  }
}

extension ThermalPressure {
  /// nil while not throttling
  var color: Color? {
    switch self {
    case .nominal: nil
    case .moderate: .orange
    case .heavy, .trapping, .sleeping: .red
    }
  }
}

// MARK: - Addresses

private struct AddressList: View {
  let server: ServerController

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack {
        Text("Addresses").font(.headline)
        Spacer()
        Button("Refresh", systemImage: "arrow.clockwise") { server.refreshAddresses() }
          .labelStyle(.iconOnly)
          .buttonStyle(.borderless)
      }
      Table(server.addresses) {
        TableColumn("Interface") { addr in
          Text(addr.displayName).help(addr.interface)
        }
        .width(min: 90, ideal: 130)
        TableColumn("Address") { addr in
          Text(verbatim: "\(addr.address):\(server.port)")
            .monospaced()
            .textSelection(.enabled)
        }
        TableColumn("") { addr in
          Button("Copy") {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString("\(addr.address):\(server.port)", forType: .string)
          }
          .buttonStyle(.borderless)
        }
        .width(44)
      }
      .tableStyle(.bordered(alternatesRowBackgrounds: true))
      .frame(minHeight: 96, maxHeight: 140)
      Text("Wired: a USB Ethernet adapter on the comma, an Ethernet cable to this Mac, Settings → lan gpu → usb network on, server empty; the comma finds this Mac by itself. Over Wi-Fi, enter one of these addresses as the server instead.")
        .font(.caption)
        .foregroundStyle(.secondary)
    }
  }
}

// MARK: - Session

private struct SessionInfo: View {
  let server: ServerController

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      Text("Session").font(.headline)
      LabeledContent("Client", value: server.status.lastClient ?? "—")
      LabeledContent("Model", value: server.status.ready ? server.status.modelName ?? "Ready" : "Loading")
      LabeledContent("History", value: server.status.historyFrames > 0 ? "\(server.status.historyFrames.formatted()) frames" : "—")
      LabeledContent("Backend", value: backend)
      LabeledContent("Thermal") {
        Text(thermalSummary)
          .foregroundStyle(server.status.recentThermal.last?.pressure.color ?? .primary)
          .help(throttleHistory)
      }
      LabeledContent("Checkpoint") {
        Text(server.status.modelCheckpoint.split(separator: "/").last.map(String.init) ?? "—")
          .help(server.status.modelCheckpoint)
          .textSelection(.enabled)
      }
    }
    .font(.callout)
  }

  /// What runs the model; not known until it is loaded.
  private var backend: String {
    switch server.status.backend {
    case "": "—"
    case "coreml": "Core ML, Neural Engine"
    default: "MLX \(server.device)"
    }
  }

  /// e.g. "Nominal · 72 °C max" / "Moderate since 12m into a drive, at 98 °C"
  private var thermalSummary: String {
    guard let now = server.status.recentThermal.last else { return "—" }
    let max = now.socMaxTempC.map { String(format: " · %.0f °C max", $0) } ?? ""
    guard now.pressure.isThrottling, let entered = server.status.thermalEvents.last else {
      return now.pressure.rawValue.capitalized + max
    }
    return now.pressure.rawValue.capitalized + Self.describe(entered)
  }

  /// every recorded pressure change, for the tooltip
  private var throttleHistory: String {
    let events = server.status.thermalEvents
    guard !events.isEmpty else { return String(app: "No thermal pressure changes since the server started") }
    return events.map { e in
      "\(e.pressure.rawValue.capitalized) at \(Duration.seconds(e.uptimeSeconds).short) uptime" + Self.describe(e)
    }.joined(separator: "\n")
  }

  private static func describe(_ e: ThermalEvent) -> String {
    let serving = e.servingSeconds.map { " after \(Duration.seconds($0).short) serving" } ?? ""
    let temp = e.socMaxTempC.map { String(format: " at %.0f °C", $0) } ?? ""
    return serving + temp
  }
}

extension Duration {
  /// "42s", "12m", "1h 5m"
  var short: String {
    let s = Int(components.seconds)
    if s < 60 { return "\(s)s" }
    if s < 3600 { return "\(s / 60)m" }
    return "\(s / 3600)h \(s % 3600 / 60)m"
  }
}
