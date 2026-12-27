import Foundation
import SwiftUI

@main
struct BamyanggangApp: App {
  @State private var server: ServerController
  @State private var updater = Updater()
  @State private var models: ModelStore

  init() {
    // Keep fp32 layers at full 23-bit precision on NAX GPUs (fp16 layers still use NAX).
    setenv("MLX_ENABLE_TF32", "0", 0)
    let models = ModelStore()
    _models = State(initialValue: models)
    _server = State(initialValue: ServerController(models: models))
  }

  var body: some Scene {
    MenuBarExtra {
      MenuContent(server: server, updater: updater)
        .environment(\.locale, LanguageSetting.shared.locale)
    } label: {
      Image(nsImage: menuBarImage(server.menuBarSymbol))
    }

    Window("Bamyanggang", id: "dashboard") {
      DashboardView(server: server)
        .environment(\.locale, LanguageSetting.shared.locale)
        .frame(minWidth: 760, idealWidth: 920, minHeight: 520, idealHeight: 560)
        // a menu bar app (LSUIElement) that is in the Dock while the dashboard is open
        .onAppear {
          NSApp.setActivationPolicy(.regular)
          NSApp.activate()
        }
        .onDisappear { NSApp.setActivationPolicy(.accessory) }
    }
    .windowToolbarStyle(.unified)
    .defaultLaunchBehavior(.presented)

    Settings {
      SettingsView(server: server, updater: updater, models: models)
        .environment(\.locale, LanguageSetting.shared.locale)
    }
  }
}

/// MenuBarExtra draws SwiftUI symbols at 13pt, a size smaller than the status items next to it.
private func menuBarImage(_ symbol: String) -> NSImage {
  let image = NSImage(systemSymbolName: symbol, accessibilityDescription: "Bamyanggang")?
    .withSymbolConfiguration(.init(pointSize: 16, weight: .regular)) ?? NSImage()
  image.isTemplate = true
  return image
}

private struct MenuContent: View {
  @Bindable var server: ServerController
  let updater: Updater
  @Environment(\.openWindow) private var openWindow
  @Environment(\.openSettings) private var openSettings

  var body: some View {
    Text(server.stateDescription)
    if let addr = server.addresses.first {
      Text("\(addr.address):\(String(server.port))")
    }
    Divider()
    Button(server.isRunning ? "Stop Server" : "Start Server") { server.toggle() }
    Toggle("Stay Awake with the Lid Closed", isOn: $server.staysAwakeClosed)
    if server.isSleepStuck { Button("Let This Mac Sleep Again…") { server.letSleep() } }
    Button("Open Dashboard…") {
      openWindow(id: "dashboard")
      NSApp.activate()
    }
    Button("Settings…") {
      // a menu bar app is not active when its menu is used; without a window of ours already up,
      // SettingsLink opens Settings behind the frontmost app
      NSApp.activate()
      openSettings()
      DispatchQueue.main.async {
        NSApp.windows.first { $0.identifier?.rawValue == "com_apple_SwiftUI_Settings_window" }?.makeKeyAndOrderFront(nil)
      }
    }
    .keyboardShortcut(",")
    // Not on a build of your own (make install), which every release would look newer than.
    if updater.available, !updater.version.isEmpty, let found = updater.found {
      Divider()
      // Choosing it is the consent: it says the app restarts, which stops the server for a moment.
      Button("Update to \(found.version) and Restart") { Task { await updater.install() } }
        .disabled(updater.busy)
    }
    Divider()
    Button("Quit Bamyanggang") { NSApp.terminate(nil) }.keyboardShortcut("q")
  }
}
