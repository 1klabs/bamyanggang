import SwiftUI
import BamyanggangCore

/// Settings › Model: the profiles on the left with + and − below them, the chosen one on the right.
struct ModelPane: View {
  let server: ServerController
  let models: ModelStore
  @State private var selection: ModelProfile.ID?
  @State private var adding = false
  @State private var removing: ModelProfile?

  private var selected: ModelProfile? { models.profiles.first { $0.id == selection } }

  var body: some View {
    HStack(spacing: 0) {
      VStack(spacing: 0) {
        List(models.profiles, selection: $selection) { profile in
          ProfileRow(profile: profile, mode: models.mode(profile), status: status(profile))
            .contextMenu {
              Button("Use This Model") { server.use(profile) }.disabled(!canUse(profile))
              Button("Show in Finder") { showInFinder(profile) }.disabled(!profile.isReady)
              Divider()
              Button("Remove…", role: .destructive) { removing = profile }.disabled(!canRemove(profile))
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
        .onDeleteCommand { if let selected, canRemove(selected) { removing = selected } }
        Divider()
        HStack(spacing: 0) {
          Button { adding = true } label: { Image(systemName: "plus").frame(width: 28, height: 24).contentShape(.rect) }
            .help("Add a model").accessibilityLabel("Add a model")
          Button { removing = selected } label: { Image(systemName: "minus").frame(width: 28, height: 24).contentShape(.rect) }
            .help("Remove the selected model").accessibilityLabel("Remove the selected model")
            .disabled(selected.map { !canRemove($0) } ?? true)
          Spacer()
        }
        .buttonStyle(.borderless)
        .padding(4)
      }
      .frame(width: 220)
      Divider()
      Group {
        if let selected {
          detail(selected)
        } else {
          ContentUnavailableView {
            Label(models.profiles.isEmpty ? "No Models" : "No Model Selected", systemImage: "cpu")
          } description: {
            Text(models.profiles.isEmpty ? "Add one of comma's driving models to run it on this Mac." : "Choose a model on the left.")
          } actions: {
            if models.profiles.isEmpty { Button("Add Model…") { adding = true } }
          }
        }
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
    .onAppear { selection = selection ?? server.profile?.id ?? models.profiles.first?.id }
    .sheet(isPresented: $adding) {
      AddModelSheet(models: models) { selection = $0.id } ready: { useIfFirst($0) }
    }
    .confirmationDialog("Remove \(removing.map { "\($0.name) (\(models.mode($0).label))" } ?? "")?", isPresented: .init(get: { removing != nil }, set: { if !$0 { removing = nil } }),
                        presenting: removing) { profile in
      Button("Remove", role: .destructive) {
        server.forget(profile)
        models.remove(profile)
        if selected == nil { selection = models.profiles.first?.id }
      }
    } message: { profile in
      Text(models.deletesFiles(profile) ? "Its files are deleted too. You can install it again."
           : "Only the profile is removed. The model's files stay where they are.")
    }
  }

  private func detail(_ profile: ModelProfile) -> some View {
    Form {
      Section {
        LabeledContent {
          switch models.work[profile.id] {
          case .downloading(let fraction):
            ProgressView(value: fraction).frame(width: 110).accessibilityLabel("Downloading")
            Text(fraction, format: .percent.precision(.fractionLength(0))).monospacedDigit().foregroundStyle(.secondary)
            Button("Cancel") { models.cancel(profile) }
          case .converting:
            ProgressView().controlSize(.small)
          case nil where models.failures[profile.id] != nil:
            Button("Try Again") { models.retry(profile) { useIfFirst($0) } }
          case nil where server.profile == profile:
            EmptyView()
          case nil:
            Button("Use This Model") { server.use(profile) }.disabled(!canUse(profile))
          }
        } label: {
          Text(profile.name).font(.headline)
          Text(status(profile).text)
        }
      } footer: {
        if let failure = models.failures[profile.id] ?? (server.profile == profile ? server.switchFailure : nil) {
          Text(failure).foregroundStyle(.red)
        } else if server.isDriving, server.profile != profile {
          Text("The comma is driving on another model. Switch when it is parked.")
        } else if server.profile != profile, models.work[profile.id] == nil {
          Text("Switching restarts the server.")
        }
      }
      Section {
        LabeledContent {
          Text(models.mode(profile).label)
        } label: {
          Text("Mode")
          Text(models.mode(profile).explanation)
        }
        LabeledContent("Checkpoint") { path(profile.checkpoint) }
        LabeledContent("Location") {
          HStack {
            path((profile.path as NSString).abbreviatingWithTildeInPath)
            Button("Show in Finder", systemImage: "magnifyingglass.circle.fill") { showInFinder(profile) }
              .labelStyle(.iconOnly).buttonStyle(.borderless).disabled(!profile.isReady)
          }
        }
        LabeledContent("Device", value: models.mode(profile) == .neuralEngine ? "Neural Engine" : server.device)
      }
    }
    .formStyle(.grouped)
  }

  private func path(_ text: String) -> some View {
    Text(text).lineLimit(1).truncationMode(.middle).help(text).textSelection(.enabled)
  }

  private func status(_ profile: ModelProfile) -> (text: String, color: Color) {
    if models.work[profile.id] == .converting { return ("Converting…", .orange) }
    if models.work[profile.id] != nil { return ("Downloading…", .orange) }
    if models.failures[profile.id] != nil { return ("Not installed", .red) }
    if !profile.isReady { return ("Its folder is gone", .red) }
    guard server.profile == profile else { return ("Not in use", .secondary) }
    switch server.state {
    case .running: return ("Running", .green)
    case .starting: return ("Loading…", .orange)
    case .stopped: return ("Selected, server stopped", .secondary)
    case .failed(let message): return ("Failed: \(message)", .red)
    }
  }

  private func canUse(_ profile: ModelProfile) -> Bool {
    server.profile != profile && !server.isDriving && profile.isReady && models.work[profile.id] == nil && models.failures[profile.id] == nil
  }

  private func canRemove(_ profile: ModelProfile) -> Bool {
    models.work[profile.id] == nil && !(server.profile == profile && server.isRunning)
  }

  /// The first model: nothing to choose between.
  private func useIfFirst(_ profile: ModelProfile) {
    if server.profile?.isReady != true { server.use(profile) }
  }

  private func showInFinder(_ profile: ModelProfile) {
    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: profile.path)])
  }
}

private struct ProfileRow: View {
  let profile: ModelProfile
  let mode: ModelMode
  let status: (text: String, color: Color)

  var body: some View {
    HStack {
      Label {
        VStack(alignment: .leading) {
          Text(profile.name).lineLimit(1)
          Text(mode.label).font(.caption).foregroundStyle(.secondary)
        }
      } icon: {
        Image(systemName: "cpu")
      }
      Spacer()
      Circle().fill(status.color).frame(width: 8, height: 8)
    }
    .help(status.text)
    .accessibilityElement(children: .combine)
    .accessibilityValue(status.text)
  }
}

/// +: which model, where to, and how to run it.
private struct AddModelSheet: View {
  let models: ModelStore
  let added: (ModelProfile) -> Void
  /// once it can run
  let ready: @MainActor (ModelProfile) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var choice: CatalogModel.ID? = CatalogModel.all.first?.id
  @State private var parent = ModelStore.directory
  @State private var quantization = Quantization.none
  @State private var advanced = false
  @State private var failure: String?

  private var model: CatalogModel? { CatalogModel.all.first { $0.id == choice } }
  private var destination: String { model.map { ModelStore.folder($0, quantization, in: parent).path } ?? parent.path }
  private var exists: Bool { models.has(path: destination) }

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Which model do you want to install?").font(.headline)
      List(CatalogModel.all, selection: $choice) { model in
        HStack {
          VStack(alignment: .leading) {
            Text(model.name)
            Text(model.released).font(.caption).foregroundStyle(.secondary)
          }
          Spacer()
          Group {
            if ModelStore.isModel(ModelStore.folder(model, quantization, in: parent).path) {
              Text("On this Mac")
            } else if ModelStore.isModel(ModelStore.folder(model, .none, in: parent).path) {
              Text("No download needed")
            } else {
              Text(model.bytes, format: .byteCount(style: .file))
            }
          }
          .foregroundStyle(.secondary)
        }
      }
      .listStyle(.bordered)
      .frame(height: 252)

      LabeledContent("Install to:") {
        Text((destination as NSString).abbreviatingWithTildeInPath)
          .lineLimit(1).truncationMode(.middle).help(destination).foregroundStyle(.secondary)
        Spacer()
        Button("Choose…", action: chooseParent)
      }

      DisclosureGroup("Advanced Options", isExpanded: $advanced) {
        VStack(alignment: .leading, spacing: 6) {
          Picker("Quantization:", selection: $quantization) {
            ForEach(Quantization.allCases, id: \.self) { Text($0.label) }
          }
          .fixedSize()
          Text("None runs the model as comma made it. 8-bit takes about half the space and is a few percent faster, but changes its outputs by about 1% and hasn't been tested on the road.")
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 6)
      }

      if let failure { Text(failure).foregroundStyle(.red) }
      if exists { Text("This model is already in the list.").foregroundStyle(.secondary) }

      HStack {
        Button("Use Existing Folder…", action: chooseExisting)
        Spacer()
        Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
        Button("Install") {
          guard let model else { return }
          added(models.install(model, in: parent, quantization: quantization, then: ready))
          dismiss()
        }
        .keyboardShortcut(.defaultAction)
        .disabled(model == nil || exists)
      }
    }
    .padding(20)
    .frame(width: 500)
  }

  private func chooseFolder(_ message: String) -> URL? {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.canCreateDirectories = true
    panel.message = message
    return panel.runModal() == .OK ? panel.url : nil
  }

  private func chooseParent() {
    if let url = chooseFolder("Choose where to put the model. It gets a folder of its own there.") { parent = url }
  }

  private func chooseExisting() {
    guard let url = chooseFolder("Choose a converted model (a folder with graph.json and weights.safetensors)") else { return }
    do {
      let profile = try models.add(folder: url.path)
      added(profile)
      ready(profile)
      dismiss()
    } catch {
      failure = error.localizedDescription
    }
  }
}
