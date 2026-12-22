import ServiceManagement
import SwiftUI
import BamyanggangServer

/// Standard macOS settings window: toolbar tabs, each pane a grouped form like System Settings.
struct SettingsView: View {
  @Bindable var server: ServerController
  let updater: Updater

  var body: some View {
    TabView {
      Tab("General", systemImage: "gearshape") {
        GeneralPane(server: server, updater: updater).frame(height: 440)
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
  let updater: Updater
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

      UpdatesSection(updater: updater)
    }
    .formStyle(.grouped)
  }
}

/// Checks for a newer build and installs it, as ../inaba's Updates section does.
private struct UpdatesSection: View {
  @Bindable var updater: Updater
  @State private var askGh = false
  @State private var confirming = false

  var body: some View {
    Section {
      LabeledContent("Version") {
        Text(verbatim: updater.version.isEmpty ? "Built by hand" : updater.version).textSelection(.enabled)
      }
      Picker("Channel", selection: $updater.channel) {
        ForEach(Updater.Channel.allCases) { Text($0.name).tag($0) }
      }
      .disabled(updater.busy)
      Picker(selection: $updater.checkEvery) {
        Text("Never").tag(0)
        Text("Every Hour").tag(1)
        Text("Every 6 Hours").tag(6)
        Text("Every Day").tag(24)
        Text("Every Week").tag(168)
      } label: {
        Text("Check Automatically")
        Text("Asks GitHub for a newer build of the channel this often, which lets GitHub see this Mac's IP address. Nightly builds are not checked.")
      }
    } header: {
      Text("Updates")
    } footer: {
      HStack(alignment: .firstTextBaseline) {
        Text(updater.busy ? "Working…" : updater.said).textSelection(.enabled)
        Spacer()
        if updater.available, let found = updater.found {
          Button("Update to \(found.version)…") { confirming = true }.buttonStyle(.borderedProminent)
        } else {
          Button(updater.channel == .nightly ? "Check for Updates…" : "Check for Updates") {
            if updater.channel == .nightly { askGh = true } else { Task { await updater.check() } }
          }
        }
      }
      .disabled(updater.busy)
    }
    // Lending the user's own GitHub sign-in is asked each time, as inaba asks it.
    .confirmationDialog("Fetch nightly builds with gh?", isPresented: $askGh) {
      Button("Use gh") { Task { await updater.check() } }
      Button("Not now", role: .cancel) {}
    } message: {
      Text("Nightly builds are GitHub Actions artifacts: Bamyanggang fetches them with the gh CLI, as the GitHub account signed in to it.")
    }
    .confirmationDialog("Update Bamyanggang?", isPresented: $confirming) {
      Button("Update and Restart") { Task { await updater.install() } }
      Button("Not now", role: .cancel) {}
    } message: {
      Text("It installs \(updater.found?.version ?? "the newest build") and opens it again. The server stops meanwhile and starts again if it is set to start when Bamyanggang opens.")
    }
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
