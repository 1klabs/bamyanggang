import ServiceManagement
import SwiftUI
import BamyanggangServer

/// Standard macOS settings window: toolbar tabs, each pane a grouped form like System Settings.
struct SettingsView: View {
  @Bindable var server: ServerController
  let updater: Updater
  let models: ModelStore

  var body: some View {
    TabView {
      Tab("General", systemImage: "gearshape") {
        GeneralPane(server: server, updater: updater).frame(height: 440)
      }
      Tab("Server", systemImage: "server.rack") {
        ServerPane(server: server).frame(height: 230)
      }
      Tab("Model", systemImage: "cpu") {
        ModelPane(server: server, models: models).frame(height: 620)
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
  let server: ServerController
  let models: ModelStore
  /// A folder of the user's own, which stays in the list after switching away from it.
  @AppStorage("otherModelPath") private var otherPath = ""
  @State private var deleting: CatalogModel?

  var body: some View {
    Form {
      Section {
        ForEach(CatalogModel.all) { row($0) }
        if ModelStore.isModel(otherPath) {
          ModelRow(name: ModelStore.name(of: otherPath), detail: (otherPath as NSString).abbreviatingWithTildeInPath) {
            useButton(otherPath)
          }
          .contextMenu { showInFinder(otherPath) }
        }
      } header: {
        Text("Driving Model")
      } footer: {
        VStack(alignment: .leading, spacing: 8) {
          if let failure = server.switchFailure { Text(failure).foregroundStyle(.red) }
          if server.isDriving {
            Text("The comma is driving on this model. Switch when it is parked.")
          } else {
            Text("Switching restarts the server. Models are downloaded from comma's page on Hugging Face and converted on this Mac.")
          }
          Button("Use Another Folder…", action: chooseFolder).disabled(server.isDriving)
        }
      }

      Section("Running Now") {
        LabeledContent("Model", value: server.status.ready ? server.status.modelName ?? "Unnamed" : "Not loaded")
        if server.status.ready {
          LabeledContent("Checkpoint") {
            Text(server.status.modelCheckpoint)
              .monospaced()
              .lineLimit(1)
              .truncationMode(.middle)
              .help(server.status.modelCheckpoint)
              .textSelection(.enabled)
          }
        }
        LabeledContent("Device", value: server.device)
      }
    }
    .formStyle(.grouped)
    .onAppear {
      models.refresh()
      rememberOther()
    }
    .confirmationDialog("Delete \(deleting?.name ?? "")?", isPresented: .init(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
                        presenting: deleting) { model in
      Button("Delete", role: .destructive) { models.delete(model) }
    } message: { _ in
      Text("It frees about 760 MB. You can download it again.")
    }
  }

  private func row(_ model: CatalogModel) -> some View {
    let path = ModelStore.path(model)
    let installed = models.installed.contains(model.id)
    return ModelRow(name: model.name, detail: model.released, failure: models.failures[model.id]) {
      switch models.work[model.id] {
      case .downloading(let fraction):
        ProgressView(value: fraction).frame(width: 90).accessibilityLabel("Downloading \(model.name)")
        Text(fraction, format: .percent.precision(.fractionLength(0))).monospacedDigit().foregroundStyle(.secondary)
        Button("Cancel") { models.cancel(model) }
      case .converting:
        ProgressView().controlSize(.small)
        Text("Converting…").foregroundStyle(.secondary)
      case nil where installed:
        useButton(path)
      case nil:
        Text(model.bytes, format: .byteCount(style: .file)).foregroundStyle(.secondary)
        Button("Download") {
          models.download(model) {
            // the first model: nothing to choose between
            if !ModelStore.isModel(server.modelPath) { server.use(model: path) }
          }
        }
        .accessibilityLabel("Download \(model.name)")
      }
    }
    .contextMenu {
      if installed {
        showInFinder(path)
        Button("Delete…", role: .destructive) { deleting = model }.disabled(server.modelPath == path)
      }
    }
  }

  @ViewBuilder private func useButton(_ path: String) -> some View {
    if server.modelPath == path {
      if server.state == .starting {
        ProgressView().controlSize(.small)
        Text("Loading…").foregroundStyle(.secondary)
      } else {
        Label("Selected", systemImage: "checkmark").foregroundStyle(.tint)
      }
    } else {
      Button("Use") { server.use(model: path) }
        .disabled(server.isDriving)
        .accessibilityLabel("Use \(ModelStore.name(of: path))")
    }
  }

  private func showInFinder(_ path: String) -> some View {
    Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
  }

  private func rememberOther() {
    let path = server.modelPath
    if ModelStore.isModel(path), !CatalogModel.all.contains(where: { ModelStore.path($0) == path }) { otherPath = path }
  }

  private func chooseFolder() {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.message = "Choose a model folder made by tools/onnx2mlx.py (graph.json and weights.safetensors)"
    guard panel.runModal() == .OK, let url = panel.url else { return }
    guard ModelStore.isModel(url.path) else {
      let alert = NSAlert()
      alert.messageText = "That folder is not a converted model."
      alert.informativeText = "It needs graph.json and weights.safetensors."
      alert.runModal()
      return
    }
    server.use(model: url.path)
    rememberOther()
  }
}

/// A model's name on the left; what it is doing, or can do, on the right.
private struct ModelRow<Trailing: View>: View {
  let name: String
  let detail: String
  var failure: String?
  @ViewBuilder let trailing: Trailing

  var body: some View {
    LabeledContent {
      HStack { trailing }
    } label: {
      Text(name)
      Text(detail).lineLimit(1).truncationMode(.middle)
      if let failure { Text(failure).foregroundStyle(.red) }
    }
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
