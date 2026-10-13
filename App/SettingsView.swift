import ServiceManagement
import SwiftUI
import BamyanggangServer

/// Standard macOS settings window: toolbar tabs, each pane a grouped form like System Settings.
struct SettingsView: View {
  @Bindable var server: ServerController

  var body: some View {
    TabView {
      Tab("General", systemImage: "gearshape") {
        GeneralPane(server: server).frame(height: 250)
      }
      Tab("Server", systemImage: "server.rack") {
        ServerPane(server: server).frame(height: 230)
      }
      Tab("Model", systemImage: "cpu") {
        ModelPane(server: server).frame(height: 300)
      }
      Tab("Network", systemImage: "network") {
        NetworkPane(server: server).frame(height: 300)
      }
    }
    .frame(width: 520)
  }
}

// MARK: - General

private struct GeneralPane: View {
  @Bindable var server: ServerController
  @State private var openAtLogin = SMAppService.mainApp.status == .enabled
  @State private var loginError: String?

  var body: some View {
    Form {
      Section {
        Toggle("Open at login", isOn: $openAtLogin)
          .onChange(of: openAtLogin) { _, on in
            do {
              if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
              loginError = nil
            } catch {
              loginError = error.localizedDescription
              openAtLogin = SMAppService.mainApp.status == .enabled
            }
          }
        Toggle("Start server when Bamyanggang opens", isOn: $server.autoStart)
      } footer: {
        if let loginError { Text(loginError).foregroundStyle(.red) }
      }

      Section {
        Toggle("Prevent idle sleep while serving", isOn: $server.preventSleep)
      } footer: {
        Text("Closing the lid still sleeps a Mac on battery. Keep it open, or run it on power with an external display.")
      }
    }
    .formStyle(.grouped)
  }
}

// MARK: - Server

private struct ServerPane: View {
  @Bindable var server: ServerController

  var body: some View {
    Form {
      Section {
        TextField("Port", value: $server.port, format: .number.grouping(.never))
          .multilineTextAlignment(.trailing)
          .disabled(server.isRunning)
      } footer: {
        if server.isRunning { Text("Stop the server to change the port.") }
      }

      Section {
        LabeledContent("Protocol", value: "KServe v2")
        LabeledContent("Endpoint") {
          Text(verbatim: "/v2/models/\(Engine.modelName)/infer")
            .monospaced()
            .textSelection(.enabled)
        }
      }
    }
    .formStyle(.grouped)
  }
}

// MARK: - Model

private struct ModelPane: View {
  @Bindable var server: ServerController

  var body: some View {
    Form {
      Section {
        LabeledContent("Folder") {
          Text(URL(fileURLWithPath: server.modelPath).lastPathComponent)
            .help(server.modelPath)
          Button("Choose…", action: chooseModel)
            .disabled(server.isRunning)
        }
      } footer: {
        Text("Converted with tools/onnx2mlx.py: graph.json and weights.safetensors.")
      }

      Section("Loaded Model") {
        LabeledContent("Checkpoint") {
          Text(shortCheckpoint)
            .monospaced()
            .help(server.status.modelCheckpoint)
            .textSelection(.enabled)
        }
        LabeledContent("Warm-up", value: server.status.warmupFrames > 0 ? "\(server.status.warmupFrames) frames" : "—")
        LabeledContent("Device", value: server.device)
      }
    }
    .formStyle(.grouped)
  }

  private var shortCheckpoint: String {
    guard !server.status.modelCheckpoint.isEmpty else { return "Not loaded" }
    let parts = server.status.modelCheckpoint.split(separator: "/")
    return parts.count > 1 ? "\(parts.first!.prefix(8))…/\(parts.last!)" : server.status.modelCheckpoint
  }

  private func chooseModel() {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.message = "Choose a converted model folder (graph.json + weights.safetensors)"
    if panel.runModal() == .OK, let url = panel.url { server.modelPath = url.path }
  }
}

// MARK: - Network

private struct NetworkPane: View {
  let server: ServerController

  var body: some View {
    Form {
      Section {
        if server.addresses.isEmpty {
          Text("No network").foregroundStyle(.secondary)
        }
        ForEach(server.addresses) { addr in
          LabeledContent {
            Text(verbatim: "\(addr.address):\(server.port)")
              .monospaced()
              .textSelection(.enabled)
          } label: {
            Text(addr.displayName)
            Text(addr.interface)
          }
        }
      } header: {
        HStack {
          Text("This Mac")
          Spacer()
          Button("Refresh", systemImage: "arrow.clockwise") { server.refreshAddresses() }
            .labelStyle(.iconOnly)
            .buttonStyle(.borderless)
        }
      } footer: {
        Text("Wired: a USB Ethernet adapter on the comma, an Ethernet cable to this Mac, Settings → lan gpu → usb network on, server empty. Over Wi-Fi, enter one of these addresses as the server instead.")
      }
    }
    .formStyle(.grouped)
  }
}
