import BamyanggangProtocol
import SwiftUI

/// The rest of what the server reports, off the dashboard: the client and its sequence, errors,
/// totals, the model, and every thermal pressure change.
struct SessionView: View {
  @Environment(MetricsStore.self) private var store

  var body: some View {
    NavigationStack {
      List {
        if let s = store.status {
          Section("Client") {
            LabeledContent("Address", value: s.lastClient ?? "—")
            LabeledContent("Last frame", value: s.secondsSinceLastRequest.map { "\(DashboardView.short($0)) ago" } ?? "—")
            LabeledContent("History", value: "\(s.historyFrames.formatted()) frames")
          }
          Section("Frames") {
            LabeledContent("Inferred", value: s.requests.formatted())
            LabeledContent("Errors") {
              Text(s.requests > 0 ? String(format: "%d (%.2f%%)", s.errors, Double(s.errors) / Double(s.requests) * 100)
                                  : "\(s.errors)")
                .foregroundStyle(s.errors > 0 ? .red : .secondary)
            }
            LabeledContent("Received", value: ByteCountFormatter.string(fromByteCount: Int64(s.bytesIn), countStyle: .binary))
            LabeledContent("Sent", value: ByteCountFormatter.string(fromByteCount: Int64(s.bytesOut), countStyle: .binary))
          }
          Section("Server") {
            LabeledContent("Model", value: s.modelName ?? "—")
            LabeledContent("Checkpoint") {
              Text(s.modelCheckpoint.split(separator: "/").last.map(String.init) ?? "—").lineLimit(1).truncationMode(.middle)
            }
            LabeledContent("Backend", value: s.backend)
            LabeledContent("Uptime", value: DashboardView.short(s.uptimeSeconds))
          }
          if let thermal = s.thermal {
            Section("Thermal") {
              if let c = thermal.batteryTempC { LabeledContent("Battery", value: String(format: "%.0f °C", c)) }
              if thermal.events.isEmpty {
                Text("No throttling since the server started").foregroundStyle(.secondary)
              }
              ForEach(Array(thermal.events.reversed().enumerated()), id: \.offset) { _, e in
                LabeledContent {
                  Text(DashboardView.describe(e, now: s.uptimeSeconds)).monospacedDigit()
                } label: {
                  Text(e.pressure.rawValue.capitalized).foregroundStyle(e.pressure.color ?? .green)
                }
              }
            }
          }
        } else {
          Text(store.summary).foregroundStyle(.secondary)
        }
      }
      .navigationTitle("Session")
    }
  }
}
