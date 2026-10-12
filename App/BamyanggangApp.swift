import SwiftUI

@main
struct BamyanggangApp: App {
  @State private var server = ServerController()

  var body: some Scene {
    MenuBarExtra {
      MenuContent(server: server)
    } label: {
      Image(nsImage: menuBarImage(server.menuBarSymbol))
    }

    Window("Bamyanggang", id: "dashboard") {
      DashboardView(server: server)
        .frame(minWidth: 640, idealWidth: 720, minHeight: 520, idealHeight: 560)
    }
    .windowToolbarStyle(.unified)
    .defaultLaunchBehavior(.presented)

    Settings {
      SettingsView(server: server)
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
  let server: ServerController
  @Environment(\.openWindow) private var openWindow
  @Environment(\.openSettings) private var openSettings

  var body: some View {
    Text(server.stateDescription)
    if let addr = server.addresses.first {
      Text("\(addr.address):\(String(server.port))")
    }
    Divider()
    Button(server.isRunning ? "Stop Server" : "Start Server") { server.toggle() }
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
    Divider()
    Button("Quit Bamyanggang") { NSApp.terminate(nil) }.keyboardShortcut("q")
  }
}
