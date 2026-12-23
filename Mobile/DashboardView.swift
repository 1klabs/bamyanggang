import BamyanggangProtocol
import Charts
import SwiftUI

/// One screen, no scrolling: the state, then latency, the link and the Mac's temperature, each a
/// graph with its current figures in its own header. Client, errors and the rest: SessionView.
struct DashboardView: View {
  @Environment(MetricsStore.self) private var store

  var body: some View {
    NavigationStack {
      Group {
        if store.connection == .notConfigured {
          ContentUnavailableView("No server", systemImage: "server.rack",
                                 description: Text("Set the Mac running Bamyanggang in Settings."))
        } else {
          VStack(alignment: .leading, spacing: 14) {
            header
            latencyChart
            bandwidthChart
            temperatureChart
          }
          .padding([.horizontal, .bottom])
        }
      }
      .navigationTitle("Bamyanggang")
      .navigationBarTitleDisplayMode(.inline)
    }
  }

  private var header: some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(store.summary).font(.title2.bold())
        .foregroundStyle(store.connection == .connected ? Color.primary : Color.secondary)
      if let status = store.status {
        Text(status.modelName ?? status.modelCheckpoint).font(.subheadline).foregroundStyle(.secondary).lineLimit(1)
      }
    }
  }

  /// p50 big, p99 underneath
  private var latencyChart: some View {
    let s = store.status
    return section("Inference latency", value: Text(s?.inferP50Ms.map { String(format: "%.1f ms", $0) } ?? "—"),
                   detail: Text(s?.inferP99Ms.map { String(format: "p99 %.1f ms", $0) } ?? "")) {
      Chart {
        ForEach(Array((s?.recentLatencyMs ?? []).enumerated()), id: \.offset) { i, v in
          LineMark(x: .value("Request", i), y: .value("ms", v))
        }
      }
      .chartXAxis(.hidden)
    }
  }

  /// received / sent in the lines' colours, the frame rate and what a frame costs underneath
  private var bandwidthChart: some View {
    let bw = store.bandwidth
    let value = bw.map {
      Text(String(format: "↓%.1f", $0.mbpsIn)).foregroundStyle(Color.accentColor)
        + Text(String(format: "  ↑%.1f", $0.mbpsOut)).foregroundStyle(.secondary) + Text(" Mbps")
    } ?? Text("—")
    var detail = store.rateHz.map { String(format: "%.1f Hz", $0) } ?? ""
    if let bw, let hz = store.rateHz, hz > 0.5 {
      let kb = { (mbps: Double) in mbps * 1e6 / 8 / hz / 1024 }
      detail += String(format: " · ↓%.0f KB  ↑%.0f KB per frame", kb(bw.mbpsIn), kb(bw.mbpsOut))
    }
    return section("Link", value: value, detail: Text(detail)) {
      Chart {
        ForEach(Array(store.bandwidthHistory.enumerated()), id: \.offset) { i, v in
          LineMark(x: .value("Second", i), y: .value("Mbps", v.mbpsIn), series: .value("", "Received"))
            .foregroundStyle(by: .value("", "Received"))
          LineMark(x: .value("Second", i), y: .value("Mbps", v.mbpsOut), series: .value("", "Sent"))
            .foregroundStyle(by: .value("", "Sent"))
        }
      }
      .chartForegroundStyleScale(["Received": Color.accentColor, "Sent": Color.secondary])
      .chartLegend(.hidden)
      .chartXAxis(.hidden)
    }
  }

  /// the Mac's SoC over the last 10 minutes, throttled seconds shaded; mean big, the hottest
  /// sensor, pressure and the latest throttling (when, how far into a drive, how hot) underneath
  private var temperatureChart: some View {
    let s = store.status
    let thermal = s?.thermal
    return section("Mac temperature",
                   value: Text(thermal?.socTempC.map { String(format: "%.0f °C", $0) } ?? "—")
                     .foregroundStyle(thermal?.pressure.color ?? .primary),
                   detail: thermalDetail) {
      Chart {
        ForEach(Array(store.thermalHistory.enumerated()), id: \.offset) { i, t in
          if t.pressure.isThrottling {
            RectangleMark(xStart: .value("Second", i), xEnd: .value("Second", i + 1))
              .foregroundStyle(t.pressure.color ?? .orange)
              .opacity(0.2)
          }
          if let c = t.socMaxTempC {
            LineMark(x: .value("Second", i), y: .value("°C", c), series: .value("", "Hottest"))
              .foregroundStyle(by: .value("", "Hottest"))
          }
          if let c = t.socTempC {
            LineMark(x: .value("Second", i), y: .value("°C", c), series: .value("", "Mean"))
              .foregroundStyle(by: .value("", "Mean"))
          }
        }
      }
      .chartForegroundStyleScale(["Hottest": Color.orange, "Mean": Color.accentColor])
      .chartLegend(.hidden)
      .chartXAxis(.hidden)
    }
  }

  /// "hottest 61 °C · Nominal · no throttling" / "hottest 98 °C · Moderate 3m ago · 14m into a drive · 98 °C"
  private var thermalDetail: Text {
    guard let status = store.status, let t = status.thermal else { return Text("") }
    let hottest = t.socMaxTempC.map { Text(String(format: "hottest %.0f °C · ", $0)).foregroundStyle(.orange) } ?? Text("")
    guard let e = t.events.last(where: { $0.pressure.isThrottling }) else {
      return hottest + Text("\(t.pressure.rawValue.capitalized) · no throttling")
    }
    return hottest + Text("\(e.pressure.rawValue.capitalized) \(Self.describe(e, now: status.uptimeSeconds))")
      .foregroundStyle(e.pressure.color ?? .secondary)
  }

  /// title and its figure on one line, a detail line under it, the graph filling what's left
  private func section<Content: View>(_ title: LocalizedStringKey, value: Text, detail: Text,
                                      @ViewBuilder content: () -> Content) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      HStack(alignment: .firstTextBaseline) {
        Text(title).font(.headline)
        Spacer()
        value.font(.title3.weight(.semibold).monospacedDigit()).lineLimit(1).minimumScaleFactor(0.7)
      }
      detail.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        .lineLimit(1).minimumScaleFactor(0.7)
      content()
        .frame(minHeight: 70, maxHeight: .infinity)
        .padding(.top, 4)
    }
  }

  /// "12m ago · 14m into a drive · 98 °C"
  static func describe(_ e: ThermalEvent, now: Double) -> String {
    var parts = ["\(short(now - e.uptimeSeconds)) ago"]
    if let s = e.servingSeconds { parts.append("\(short(s)) into a drive") }
    if let c = e.socMaxTempC { parts.append(String(format: "%.0f °C", c)) }
    return parts.joined(separator: " · ")
  }

  static func short(_ seconds: Double) -> String {
    let s = max(0, Int(seconds))
    if s < 60 { return "\(s)s" }
    if s < 3600 { return "\(s / 60)m" }
    return "\(s / 3600)h \(s % 3600 / 60)m"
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
