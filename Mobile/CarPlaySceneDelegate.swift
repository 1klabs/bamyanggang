import CarPlay
import UIKit

/// CarPlay (Driving Task): a list of the server's metrics, each with a small graph of its recent
/// history, refreshed every second. Driving Task apps only get CarPlay's templates, so the graphs
/// are drawn into the list items' images.
@MainActor
final class CarPlaySceneDelegate: UIResponder, CPTemplateApplicationSceneDelegate {
  private var dashboard: CarPlayDashboard?

  func templateApplicationScene(_ scene: CPTemplateApplicationScene,
                                didConnect interfaceController: CPInterfaceController) {
    let dashboard = CarPlayDashboard(traits: interfaceController.carTraitCollection)
    self.dashboard = dashboard
    interfaceController.setRootTemplate(dashboard.template, animated: false, completion: nil)
    MetricsStore.shared.start()
    dashboard.start()
  }

  func templateApplicationScene(_ scene: CPTemplateApplicationScene,
                                didDisconnectInterfaceController interfaceController: CPInterfaceController) {
    dashboard?.stop()
    dashboard = nil
    MetricsStore.shared.stop()
  }
}

@MainActor
final class CarPlayDashboard {
  let template: CPListTemplate
  private let traits: UITraitCollection
  private let state = CPListItem(text: nil, detailText: nil)
  private let latency = CPListItem(text: nil, detailText: nil)
  private let rate = CPListItem(text: nil, detailText: nil)
  private let bandwidth = CPListItem(text: nil, detailText: nil)
  private let temperature = CPListItem(text: nil, detailText: nil)
  private let session = CPListItem(text: nil, detailText: nil)
  private var timer: Timer?

  init(traits: UITraitCollection) {
    self.traits = traits
    let items = [state, latency, rate, bandwidth, temperature, session]
    for item in items {
      item.handler = { _, completion in completion() }  // nothing to open; just metrics
    }
    template = CPListTemplate(title: "Bamyanggang", sections: [
      CPListSection(items: [state]),
      CPListSection(items: [latency, rate, bandwidth, temperature], header: String(localized: "Metrics"), sectionIndexTitle: nil),
      CPListSection(items: [session], header: String(localized: "Session"), sectionIndexTitle: nil),
    ])
    template.emptyViewTitleVariants = [String(localized: "Set the server on your iPhone")]
    refresh()
  }

  func start() {
    timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
      MainActor.assumeIsolated { self?.refresh() }
    }
  }

  func stop() {
    timer?.invalidate()
    timer = nil
  }

  private func refresh() {
    let store = MetricsStore.shared
    let s = store.status
    let connected = store.connection == .connected
    let size = CPListItem.maximumImageSize
    let scale = traits.displayScale
    let dark = traits.userInterfaceStyle != .light

    state.setText(store.summary)
    let peer = store.transport == .bluetooth ? store.bluetooth.peerName : (store.server.isEmpty ? nil : store.server)
    state.setDetailText(connected ? (s?.modelName ?? s?.modelCheckpoint) : peer)
    state.setImage(UIImage(systemName: connected ? "steeringwheel" : "steeringwheel.slash"))

    latency.setText(String(localized: "Latency \(format(s?.inferP50Ms, "%.1f ms"))"))
    latency.setDetailText(String(localized: "p99 \(format(s?.inferP99Ms, "%.1f ms"))"))
    latency.setImage(Sparkline.image([(s?.recentLatencyMs ?? [], .systemBlue)], size: size, scale: scale, dark: dark))

    rate.setText(String(localized: "Rate \(format(store.rateHz, "%.1f Hz"))"))
    rate.setDetailText(s.map { String(localized: "\($0.requests) frames · \($0.errors) errors") })

    let bw = store.bandwidth
    bandwidth.setText(String(localized: "Bandwidth ↓\(format(bw?.mbpsIn, "%.0f")) ↑\(format(bw?.mbpsOut, "%.0f")) Mbps"))
    bandwidth.setDetailText(String(localized: "received · sent"))
    bandwidth.setImage(Sparkline.image([(store.bandwidthHistory.map(\.mbpsIn), .systemBlue),
                                        (store.bandwidthHistory.map(\.mbpsOut), .systemGray)],
                                       size: size, scale: scale, dark: dark))

    let thermal = s?.thermal
    temperature.setText(String(localized: "SoC \(format(thermal?.socTempC, "%.0f °C")) · \(thermal?.pressure.rawValue.capitalized ?? "—")"))
    temperature.setDetailText(thermal?.events.last.map { e in
      String(localized: "\(e.pressure.rawValue.capitalized) \(DashboardView.describe(e, now: s?.uptimeSeconds ?? 0))")
    } ?? String(localized: "hottest \(format(thermal?.socMaxTempC, "%.0f °C"))"))
    temperature.setImage(Sparkline.image([(store.thermalHistory.compactMap(\.socMaxTempC), .systemOrange),
                                          (store.thermalHistory.compactMap(\.socTempC), .systemBlue)],
                                         size: size, scale: scale, dark: dark, floor: 20))

    session.setText(String(localized: "History \(s.map { "\($0.historyFrames)" } ?? "—") frames"))
    session.setDetailText(s?.lastClient.map { String(localized: "client \($0)") })
  }

  private func format(_ value: Double?, _ spec: String) -> String {
    value.map { String(format: spec, $0) } ?? "—"
  }
}

/// A small line graph of recent values, for CarPlay list item images.
enum Sparkline {
  /// `floor`: the value at the bottom edge (temperatures don't start at 0)
  static func image(_ series: [([Double], UIColor)], size: CGSize, scale: CGFloat, dark: Bool,
                    floor: Double = 0) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = scale
    format.opaque = false
    let traits = UITraitCollection(userInterfaceStyle: dark ? .dark : .light)
    return UIGraphicsImageRenderer(size: size, format: format).image { ctx in
      let rect = CGRect(origin: .zero, size: size).insetBy(dx: 2, dy: 3)
      UIColor.secondaryLabel.resolvedColor(with: traits).withAlphaComponent(0.25).setFill()
      ctx.fill(CGRect(x: rect.minX, y: rect.maxY, width: rect.width, height: 1))
      let values = series.flatMap(\.0)
      guard let top = values.max(), top > floor else { return }
      for (points, color) in series where points.count > 1 {
        let path = UIBezierPath()
        for (i, v) in points.enumerated() {
          let p = CGPoint(x: rect.minX + rect.width * CGFloat(i) / CGFloat(points.count - 1),
                          y: rect.maxY - rect.height * CGFloat(max(0, v - floor) / (top - floor)))
          if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        color.resolvedColor(with: traits).setStroke()
        path.lineWidth = 1.5
        path.lineJoinStyle = .round
        path.stroke()
      }
    }
  }
}
