import Charts
import SwiftUI
import BamyanggangServer

/// Per-frame budget on the comma: submit -> collect (see gpu_on_lan.BUDGET_S).
private let budgetMs = 40.0

struct DashboardView: View {
  let server: ServerController

  var body: some View {
    VStack(spacing: 0) {
      SummaryBar(server: server)
      Divider()
      VStack(alignment: .leading, spacing: 20) {
        GroupBox {
          LatencyChart(samples: server.status.recentLatencyMs)
            .frame(height: 170)
            .padding(6)
        } label: {
          Text("Inference Latency")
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
      figure("p50", ms(server.status.inferP50Ms), color: latencyColor(server.status.inferP50Ms))
      Divider()
      figure("p99", ms(server.status.inferP99Ms), color: latencyColor(server.status.inferP99Ms))
      Divider()
      figure("Rate", server.isServing ? String(format: "%.1f Hz", server.requestRate) : "—")
      Divider()
      figure("Frames", server.status.requests.formatted())
      Divider()
      figure("Errors", "\(server.status.errors)", color: server.status.errors > 0 ? .red : nil)
    }
    .frame(height: 58)
    .background(.bar)
  }

  private var status: String {
    switch server.state {
    case .stopped: "Stopped"
    case .starting: "Starting"
    case .failed: "Failed"
    case .running:
      server.isServing ? (server.status.warm ? "Serving" : "Warming") : "Idle"
    }
  }

  private var statusColor: Color? {
    switch server.state {
    case .running where server.isServing: server.status.warm ? .green : .orange
    case .failed: .red
    default: nil
    }
  }

  private func figure(_ title: String, _ value: String, color: Color? = nil) -> some View {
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

  private func latencyColor(_ v: Double?) -> Color? {
    guard let v else { return nil }
    return v < budgetMs * 0.875 ? nil : v < budgetMs ? .orange : .red
  }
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
      RuleMark(y: .value("Budget", budgetMs))
        .foregroundStyle(.secondary)
        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
        .annotation(position: .top, alignment: .trailing) {
          Text("Budget").font(.caption2).foregroundStyle(.secondary)
        }
    }
    .chartXScale(domain: 0...max(119, samples.count - 1))
    .chartYScale(domain: 0...max(budgetMs * 1.25, (samples.max() ?? 0) * 1.1))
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
      Text("Over a USB-C cable the comma finds this Mac by itself: on the comma, turn on Settings → lan gpu → usb network and leave server empty. Over Wi-Fi, enter one of these addresses as the server instead.")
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
      LabeledContent("Model state") {
        if server.status.warm {
          Text("Warm")
        } else {
          ProgressView(value: Double(min(server.status.historyFrames, server.status.warmupFrames)),
                       total: Double(max(server.status.warmupFrames, 1)))
            .frame(width: 110)
        }
      }
      LabeledContent("Backend", value: "MLX \(server.device)")
      LabeledContent("Checkpoint") {
        Text(server.status.modelCheckpoint.split(separator: "/").last.map(String.init) ?? "—")
          .help(server.status.modelCheckpoint)
          .textSelection(.enabled)
      }
    }
    .font(.callout)
  }
}
