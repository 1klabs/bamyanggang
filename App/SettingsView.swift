import ServiceManagement
import SwiftUI
import BamyanggangServer

/// Standard macOS settings window: toolbar tabs, each pane a grouped form like System Settings, all of one size, so that the window stays as it is
/// from tab to tab.
struct SettingsView: View {
  @Bindable var server: ServerController
  let updater: Updater
  let models: ModelStore

  var body: some View {
    TabView {
      Tab("General", systemImage: "gearshape") {
        GeneralPane(server: server, updater: updater)
      }
      Tab("Server", systemImage: "server.rack") {
        ServerPane(server: server)
      }
      Tab("Model", systemImage: "cpu") {
        ModelPane(server: server, models: models)
      }
      Tab("Network", systemImage: "network") {
        NetworkPane(server: server)
      }
    }
    // General whole, in either language, or what a small screen has room for
    .frame(width: 680, height: min(600, (NSScreen.main?.visibleFrame.height ?? 900) - 100))
  }
}

// MARK: - General

private struct GeneralPane: View {
  @Bindable var server: ServerController
  let updater: Updater
  @Bindable private var language = LanguageSetting.shared
  @State private var openAtLogin = SMAppService.mainApp.status == .enabled
  @State private var loginError: String?

  private var lidNote: String {
    if server.isSleepStuck { return String(app: "This Mac doesn't sleep now, whatever this switch says.") }
    if !server.staysAwakeClosed { return String(app: "Off, closing the lid puts this Mac to sleep. On, the app asks for a password each time it opens.") }
    if server.isAskingForPassword { return String(app: "Takes effect once you enter an administrator's password.") }
    return server.isAwakeClosed ? String(app: "In effect until the server stops or the battery runs low.") : String(app: "Takes effect while the server runs and the battery isn't low.")
  }

  var body: some View {
    Form {
      Section {
        Picker(selection: $language.chosen) {
          Text("Same as macOS").tag(Language?.none)
          ForEach(Language.allCases) { Text(verbatim: $0.name).tag(Optional($0)) }
        } label: {
          Text("Language")
          if language.changedSinceLaunch { Text("macOS's own menus follow when the app is opened again.") }
        }
      }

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
        Toggle("Prevent idle sleep while the server runs", isOn: $server.preventSleep)
        Toggle("Stay awake with the lid closed", isOn: $server.staysAwakeClosed)
      } footer: {
        HStack(alignment: .firstTextBaseline) {
          Text(lidNote)
          if server.isSleepStuck {
            Spacer()
            Button("Let It Sleep…") { server.letSleep() }
          }
        }
      }

      Section {
        Toggle("Hold off macOS's photo and video analysis while serving", isOn: $server.holdsOffAnalysis)
      } footer: {
        Text("Keeps frames on time while the Mac charges. The display stays on meanwhile.")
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
        Text(updater.version.isEmpty ? String(app: "Built by hand") : updater.version).textSelection(.enabled)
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
        Text("Asks GitHub, which sees this Mac's IP address. Nightly builds are not checked.")
      }
    } header: {
      Text("Updates")
    } footer: {
      HStack(alignment: .firstTextBaseline) {
        Text(String(app: updater.busy ? "Working…" : updater.said)).textSelection(.enabled)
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
