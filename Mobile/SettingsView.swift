import SwiftUI

struct SettingsView: View {
  @Environment(MetricsStore.self) private var store
  @State private var server = ""
  @AppStorage("keepScreenOn") private var keepScreenOn = false

  var body: some View {
    NavigationStack {
      Form {
        Section {
          Picker("Connect over", selection: Bindable(store).transport) {
            Text("Network").tag(MetricsStore.Transport.network)
            Text("Bluetooth").tag(MetricsStore.Transport.bluetooth)
          }
          .pickerStyle(.segmented)
        } footer: {
          Text(store.transport == .network
               ? "Over Wi-Fi, Tailscale or any network where this iPhone can reach the Mac."
               : "Straight to a Mac running Bamyanggang nearby, no network needed.")
        }
        if store.transport == .network {
          Section {
            TextField("192.168.0.10:8000", text: $server)
              .keyboardType(.URL)
              .textContentType(.URL)
              .textInputAutocapitalization(.never)
              .autocorrectionDisabled()
              .submitLabel(.done)
              .onSubmit(save)
          } header: {
            Text("Server")
          } footer: {
            Text("The Mac running Bamyanggang: its address, optionally with :port (default \(String(MetricsStore.defaultPort))).")
          }
        } else {
          Section("Mac") {
            LabeledContent("Nearby", value: store.bluetooth.peerName ?? String(localized: "Searching…"))
          }
        }
        Section {
          Toggle("Keep screen on", isOn: $keepScreenOn)
        } footer: {
          Text("While this app is open, the iPhone doesn't dim or lock.")
        }
        Section {
          LabeledContent("Status", value: store.summary)
          if case .failed(let message) = store.connection {
            Text(message).font(.footnote).foregroundStyle(.secondary)
          }
        }
      }
      .navigationTitle("Settings")
      .toolbar {
        ToolbarItem(placement: .confirmationAction) {
          if store.transport == .network {
            Button("Save", action: save).disabled(server == store.server)
          }
        }
      }
      .onAppear { server = store.server }
    }
  }

  private func save() {
    store.server = server.trimmingCharacters(in: .whitespaces)
  }
}
