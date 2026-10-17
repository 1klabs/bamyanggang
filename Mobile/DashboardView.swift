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
              chart("Request rate", unit: "Hz") {
                ForEach(Array(store.rateHistory.enumerated()), id: \.offset) { i, v in
                  LineMark(x: .value("Second", i), y: .value("Hz", v))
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
    }
  }

  private func figure(_ title: LocalizedStringKey, _ value: String?) -> some View {
    VStack(spacing: 4) {
      Text(title).font(.caption).foregroundStyle(.secondary)
      Text(value ?? "—").font(.headline.monospacedDigit()).lineLimit(1).minimumScaleFactor(0.6)
    }
    .frame(maxWidth: .infinity)
    .padding(.vertical, 10)
    .background(.fill.tertiary, in: .rect(cornerRadius: 10))
  }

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
