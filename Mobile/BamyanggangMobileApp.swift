import SwiftUI

@main
struct BamyanggangMobileApp: App {
  @Environment(\.scenePhase) private var scenePhase
  @State private var polling = false
  @AppStorage("keepScreenOn") private var keepScreenOn = false

  var body: some Scene {
    WindowGroup {
      TabView {
        Tab("Dashboard", systemImage: "gauge.with.dots.needle.67percent") { DashboardView() }
        Tab("Session", systemImage: "list.bullet.rectangle") { SessionView() }
        Tab("Settings", systemImage: "gear") { SettingsView() }
      }
      .environment(MetricsStore.shared)
      .onChange(of: keepScreenOn, initial: true) { _, on in UIApplication.shared.isIdleTimerDisabled = on }
    }
    .onChange(of: scenePhase, initial: true) { _, phase in
      // poll while the phone screen is showing (CarPlay keeps its own hold on the store)
      if phase == .active { UIApplication.shared.isIdleTimerDisabled = keepScreenOn }
      if phase == .active, !polling {
        polling = true
        MetricsStore.shared.start()
      } else if phase == .background, polling {
        polling = false
        MetricsStore.shared.stop()
      }
    }
  }
}
