import SwiftUI

struct SettingsView: View {
  @Environment(MetricsStore.self) private var store
  @State private var server = ""

  var body: some View {
    NavigationStack {
      Form {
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
          Text("The Mac running Bamyanggang: its address, optionally with :port (default \(String(MetricsStore.defaultPort))). It has to be reachable from this iPhone, e.g. on the same Wi-Fi or over Tailscale.")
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
          Button("Save", action: save).disabled(server == store.server)
        }
      }
      .onAppear { server = store.server }
    }
  }

  private func save() {
    store.server = server.trimmingCharacters(in: .whitespaces)
  }
}
