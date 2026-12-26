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

// MARK: - Charts

/// Lines over time, the newest value on the right. They look like Swift Charts', but are shapes, which Core Animation draws. Swift Charts draws into surfaces of its own, and
/// macOS (27.2) checks again and again whether the screen is done with those. Each redraw can add one more such check, which goes on for as long as there are redraws, and with
/// the window on another desktop each runs ten times a second: after four hours that was 60 to 75 % of a core.
private struct LineChart: View {
  struct Line {
    var name = ""
    var color = Color.accentColor
    /// at 0, 1, 2… on the x axis; the line goes straight on over a missing one
    let values: [Double?]
  }

  let lines: [Line]
  /// where the x axis ends
  let end: Int
  let range: ClosedRange<Double>
  let unit: String
  /// parts of the x axis with a color behind the lines
  var shades: [(part: Range<Int>, color: Color)] = []

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      if lines.count > 1 {
        HStack(spacing: 8) {
          ForEach(lines, id: \.name) { line in
            HStack(spacing: 5) {
              Circle().fill(line.color).frame(width: 8, height: 8)
              Text(verbatim: line.name)
            }
          }
        }
      }
      HStack(spacing: 4) {
        GeometryReader { plot($0.size) }
        AxisLabels(heights: marks.map(height)) {
          ForEach(marks, id: \.self) { Text(verbatim: "\(Int($0)) \(unit)") }
        }
      }
    }
    .font(.subheadline)
    .foregroundStyle(.secondary)
    .accessibilityElement(children: .ignore)
    .accessibilityValue(newest)
  }

  private func plot(_ size: CGSize) -> some View {
    let x = { (place: Int) in size.width * Double(place) / Double(end) }
    return ZStack {
      ForEach(shades, id: \.part) { part, color in
        Path(CGRect(x: x(part.lowerBound), y: 0, width: x(part.upperBound) - x(part.lowerBound), height: size.height)).fill(color.opacity(0.2))
      }
      Path { path in
        for y in marks.map({ size.height * height($0) }) {
          path.move(to: CGPoint(x: 0, y: y))
          path.addLine(to: CGPoint(x: size.width, y: y))
        }
      }
      .stroke(Color(nsColor: .tertiaryLabelColor), lineWidth: 0.5)
      ForEach(lines, id: \.name) { line in
        Path { path in
          for (place, value) in line.values.enumerated() {
            guard let value else { continue }
            let point = CGPoint(x: x(place), y: size.height * height(value))
            if path.isEmpty { path.move(to: point) } else { path.addLine(to: point) }
          }
        }
        .stroke(line.color, style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
      }
    }
  }

  /// e.g. "Hottest 71 °C, Mean 64 °C"
  private var newest: String {
    lines.compactMap { line in (line.values.last ?? nil).map { (line.name.isEmpty ? "" : line.name + " ") + "\(Int($0.rounded())) \(unit)" } }.joined(separator: ", ")
  }

  /// from 0 at the top to 1 at the bottom
  private func height(_ value: Double) -> Double { (range.upperBound - value) / (range.upperBound - range.lowerBound) }

  /// The values with a line across: whole numbers, about four.
  private var marks: [Double] {
    let steps: [Double] = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000]
    let marks = steps.map { step in Array(stride(from: (range.lowerBound / step).rounded(.up) * step, through: range.upperBound, by: step)) }
    return marks.min { (abs($0.count - 4), -$0.count) < (abs($1.count - 4), -$1.count) } ?? []
  }
}

/// Labels next to an axis, each with its middle at its height (0 the top, 1 the bottom) and together as wide as the widest.
private struct AxisLabels: Layout {
  let heights: [Double]

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    CGSize(width: subviews.map { $0.sizeThatFits(.unspecified).width.rounded(.up) }.max() ?? 0, height: proposal.replacingUnspecifiedDimensions().height)
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for (label, height) in zip(subviews, heights) {
      label.place(at: CGPoint(x: bounds.minX, y: bounds.minY + bounds.height * height), anchor: .leading, proposal: .unspecified)
    }
  }
}

private struct LatencyChart: View {
  let samples: [Double]

  var body: some View {
    LineChart(lines: [.init(values: samples)], end: max(119, samples.count - 1), range: 0...max(10, (samples.max() ?? 0) * 1.1), unit: "ms")
      .accessibilityLabel("Inference Latency")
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
    LineChart(lines: [.init(name: "Received", values: samples.map { $0.in }), .init(name: "Sent", color: .secondary, values: samples.map { $0.out })],
              end: max(119, samples.count - 1), range: 0...max(1, (samples.map { max($0.in, $0.out) }.max() ?? 0) * 1.1), unit: "Mbps")
      .accessibilityLabel("Bandwidth")
  }
}

/// SoC mean and hottest sensor over the last 10 minutes; seconds the Mac was throttling shaded.
private struct TemperatureChart: View {
  let samples: [ThermalReading]

  var body: some View {
    LineChart(lines: [.init(name: "Hottest", color: .orange, values: samples.map(\.socMaxTempC)), .init(name: "Mean", values: samples.map(\.socTempC))],
              end: max(599, samples.count - 1), range: 20...max(100, (samples.compactMap(\.socMaxTempC).max() ?? 0) + 5), unit: "°C", shades: throttling)
      .accessibilityLabel("Temperature")
      .overlay {
        if samples.isEmpty {
          Text("No readings yet").foregroundStyle(.secondary)
        }
      }
  }

  private var throttling: [(part: Range<Int>, color: Color)] {
    samples.enumerated().reduce(into: []) { parts, sample in
      let (second, color) = (sample.offset, sample.element.pressure.color)
      guard let color else { return }
      if let last = parts.last, last.part.upperBound == second, last.color == color {
        parts[parts.count - 1].part = last.part.lowerBound..<(second + 1)
      } else {
        parts.append((second..<(second + 1), color))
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
