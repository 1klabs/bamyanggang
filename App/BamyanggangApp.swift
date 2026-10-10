import SwiftUI

@main
struct BamyanggangApp: App {
  @State private var server = ServerController()

  var body: some Scene {
    MenuBarExtra {
      MenuContent(server: server)
    } label: {
      Image(systemName: server.menuBarSymbol)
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

private struct MenuContent: View {
  let server: ServerController
  @Environment(\.openWindow) private var openWindow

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
    SettingsLink {
      Text("Settings…")
    }
    .keyboardShortcut(",")
    Divider()
    Button("Quit Bamyanggang") { NSApp.terminate(nil) }.keyboardShortcut("q")
  }
}
