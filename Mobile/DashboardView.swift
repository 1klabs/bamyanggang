import BamyanggangProtocol
import Charts
import SwiftUI

struct DashboardView: View {
  @Environment(MetricsStore.self) private var store

  var body: some View {
    NavigationStack {
      Group {
        if store.connection == .notConfigured {
          ContentUnavailableView("No server", systemImage: "server.rack",
                                 description: Text("Set the Mac running Bamyanggang in Settings."))
        } else {
          ScrollView {
            VStack(alignment: .leading, spacing: 16) {
              header
              figures
              chart("Inference latency", unit: "ms") {
                ForEach(Array((store.status?.recentLatencyMs ?? []).enumerated()), id: \.offset) { i, v in
                  LineMark(x: .value("Request", i), y: .value("ms", v))
                }
              }
              chart("Bandwidth", unit: "Mbps") {
                ForEach(Array(store.bandwidthHistory.enumerated()), id: \.offset) { i, v in
                  LineMark(x: .value("Second", i), y: .value("Mbps", v.mbpsIn), series: .value("", "Received"))
                    .foregroundStyle(by: .value("", "Received"))
                  LineMark(x: .value("Second", i), y: .value("Mbps", v.mbpsOut), series: .value("", "Sent"))
                    .foregroundStyle(by: .value("", "Sent"))
                }
              }
              chart("Mac temperature", unit: "°C") {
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
              throttling
            }
            .padding()
          }
        }
      }
      .navigationTitle("밤양갱")
    }
  }

  private var header: some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(store.summary).font(.title2.bold())
        .foregroundStyle(store.connection == .connected ? Color.primary : Color.secondary)
      if let status = store.status {
        Text(status.modelName ?? status.modelCheckpoint).font(.subheadline).foregroundStyle(.secondary)
      }
    }
  }

  private var figures: some View {
    let s = store.status
    return LazyVGrid(columns: [GridItem(.adaptive(minimum: 100), spacing: 12)], spacing: 12) {
      figure("Rate", store.rateHz.map { String(format: "%.1f Hz", $0) })
      figure("p50", s?.inferP50Ms.map { String(format: "%.1f ms", $0) })
      figure("p99", s?.inferP99Ms.map { String(format: "%.1f ms", $0) })
      figure("History", s.map { "\($0.historyFrames)" })
      figure("Errors", s.map { "\($0.errors)" })
      figure("Client", s?.lastClient)
      figure("SoC", s?.thermal?.socTempC.map { String(format: "%.0f °C", $0) }, color: s?.thermal?.pressure.color)
      figure("Thermal", s?.thermal.map { $0.pressure.rawValue.capitalized }, color: s?.thermal?.pressure.color)
    }
  }

  /// thermal pressure changes on the Mac: when throttling set in, how far into a drive, how hot
  @ViewBuilder private var throttling: some View {
    if let thermal = store.status?.thermal, let status = store.status {
      VStack(alignment: .leading, spacing: 6) {
        Text("Throttling").font(.headline)
        if thermal.events.isEmpty {
          Text("None since the server started").foregroundStyle(.secondary)
        }
        ForEach(Array(thermal.events.reversed().enumerated()), id: \.offset) { _, e in
          HStack {
            Text(e.pressure.rawValue.capitalized).foregroundStyle(e.pressure.color ?? .green)
            Spacer()
            Text(Self.describe(e, now: status.uptimeSeconds)).foregroundStyle(.secondary)
          }
          .font(.subheadline.monospacedDigit())
        }
      }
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

  private func figure(_ title: LocalizedStringKey, _ value: String?, color: Color? = nil) -> some View {
    VStack(spacing: 4) {
      Text(title).font(.caption).foregroundStyle(.secondary)
      Text(value ?? "—").font(.headline.monospacedDigit()).lineLimit(1).minimumScaleFactor(0.6)
        .foregroundStyle(color ?? .primary)
    }
    .frame(maxWidth: .infinity)
    .padding(.vertical, 10)
    .background(.fill.tertiary, in: .rect(cornerRadius: 10))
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

extension DashboardView {
  private func chart<Content: ChartContent>(_ title: LocalizedStringKey, unit: String,
                                            @ChartContentBuilder content: () -> Content) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      Text(title).font(.headline)
      Chart { content() }
        .chartXAxis(.hidden)
        .chartYAxisLabel(unit)
        .frame(height: 140)
    }
  }
}
