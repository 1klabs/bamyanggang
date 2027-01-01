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
      AddModelSheet(models: models, isDriving: server.isDriving) { selection = $0.id } ready: { useIfFirst($0) }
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
          case .some(let work):
            ProgressView().controlSize(.small)
            if work.canCancel { Button("Cancel") { models.cancel(profile) } }
          case nil where models.failures[profile.id] != nil:
            Button("Try Again") { models.retry(profile) { useIfFirst($0) } }
              .disabled(models.installBlock(for: profile) != nil)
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
        if models.failures[profile.id] != nil, let blocked = models.installBlock(for: profile) {
          Text(String(app: blocked)).foregroundStyle(.red)
        } else if let failure = models.failures[profile.id] ?? (server.profile == profile ? server.switchFailure.map { String(app: $0) } : nil) {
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
    if let work = models.work[profile.id] { return (work.label, .orange) }
    if models.failures[profile.id] != nil { return (String(app: "Not installed"), .red) }
    if !profile.isReady { return (String(app: "Its folder is gone"), .red) }
    guard server.profile == profile else { return (String(app: "Not in use"), .secondary) }
    switch server.state {
    case .running: return ("Running", .green)
    case .starting: return ("Loading…", .orange)
    case .stopped: return (String(app: "Selected, server stopped"), .secondary)
    case .failed: return (server.stateDescription, .red)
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
  let isDriving: Bool
  let added: (ModelProfile) -> Void
  /// once it can run
  let ready: @MainActor (ModelProfile) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var choice: CatalogModel.ID? = CatalogModel.all.first?.id
  @State private var parent = ModelStore.directory
  @State private var quantization = Quantization.none
  @State private var useCoreML = false
  /// the second step, for Core ML: what it takes
  @State private var confirming = false
  @State private var advanced = false
  @State private var failure: String?

  private var model: CatalogModel? { CatalogModel.all.first { $0.id == choice } }
  private var mode: ModelMode {
    if useCoreML, model?.worksWithCoreML == true { return .neuralEngine }
    return quantization == .int8 ? .int8 : .fp16
  }
  private var destination: String { model.map { ModelStore.folder($0, mode, in: parent).path } ?? parent.path }
  private var exists: Bool { models.has(path: destination) }
  /// sunnypilot's models are checked on the GPU while they are installed, which a drive must not wait for
  private var importBlocked: Bool { isDriving && model?.isSunnypilot == true && mode != .neuralEngine }

  var body: some View {
    Group {
      if confirming, let model { coreMLStep(model) } else { chooseStep }
    }
    .padding(20)
    .frame(width: 500)
  }

  private func install(_ model: CatalogModel) {
    added(models.install(model, in: parent, as: mode, then: ready))
    dismiss()
  }

  private var chooseStep: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Which model do you want to install?").font(.headline)
      List(CatalogModel.all, selection: $choice) { model in
        HStack {
          VStack(alignment: .leading) {
            Text(model.name)
            Text(verbatim: model.isSunnypilot ? "\(model.released) · sunnypilot" : model.released).font(.caption).foregroundStyle(.secondary)
          }
          Spacer()
          Group {
            if ModelStore.isModel(ModelStore.folder(model, model.worksWithCoreML || mode != .neuralEngine ? mode : .fp16, in: parent).path) {
              Text("On this Mac")
            } else if ModelStore.isModel(ModelStore.folder(model, .fp16, in: parent).path) {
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
          Toggle("Use Core ML", isOn: Binding(get: { mode == .neuralEngine }, set: { useCoreML = $0 }))
            .toggleStyle(.switch)
            .disabled(model?.worksWithCoreML != true)
          Text(model?.worksWithCoreML == true
               ? "Runs on the Neural Engine instead of the GPU: about twice as fast, at a fraction of the power, and about as exact."
               : "Not available for this model yet.")
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            .padding(.bottom, 6)
          Picker("Quantization:", selection: $quantization) {
            ForEach(Quantization.allCases, id: \.self) { Text($0.label) }
          }
          .fixedSize()
          .disabled(mode == .neuralEngine)
          Text(mode == .neuralEngine ? "Core ML models are always 16-bit." : "8-bit takes half the space, but changes the outputs by about 1% and hasn't been tested on the road.")
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 6)
      }

      if let failure { Text(failure).foregroundStyle(.red) }
      if exists { Text("This model is already in the list.").foregroundStyle(.secondary) }
      if !exists, importBlocked { Text("The comma is driving. Install this model when it is parked.").foregroundStyle(.red) }

      HStack {
        Button("Use Existing Folder…", action: chooseExisting)
        Spacer()
        Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
        Button(mode == .neuralEngine ? "Continue…" : "Install") {
          guard let model else { return }
          if mode == .neuralEngine { confirming = true } else { install(model) }
        }
        .keyboardShortcut(.defaultAction)
        .disabled(model == nil || exists || importBlocked)
      }
    }
  }

  private var toolsDetail: LocalizedStringKey {
    let size = CoreMLTools.bytes.formatted(.byteCount(style: .file))
    if let version = CoreMLTools.homebrewPython?.version {
      return "Apple's coremltools will be installed for Homebrew's Python \(version), \(size), in Bamyanggang's own folder. Homebrew's packages stay as they are."
    }
    return "Homebrew has no Python 3.12 or 3.13, which Apple's coremltools needs. Bamyanggang will install both in its own folder, \(size)."
  }

  /// Use this model with Core ML? What is there already, and what is still to come.
  private func coreMLStep(_ model: CatalogModel) -> some View {
    let hasModel = ModelStore.isModel(ModelStore.folder(model, .fp16, in: parent).path)
    let hasTools = CoreMLTools.isInstalled
    // the ONNX, the fp16 copy, the package and the compiled model are there together for a moment
    let needed = model.bytes * (hasModel ? 2 : 4) + (hasTools ? 0 : 2 * CoreMLTools.bytes)
    let free = ModelStore.freeSpace(at: parent)
    let hasSpace = free.map { $0 > needed } ?? true
    let size = needed.formatted(.byteCount(style: .file))
    let blocked: LocalizedStringKey? = isDriving ? "The comma is driving. Convert the model when it is parked."
      : models.isConvertingToCoreML ? "Another model is being converted. Wait until it is done." : nil
    return VStack(alignment: .leading, spacing: 14) {
      VStack(alignment: .leading, spacing: 4) {
        Text("Convert \(model.name) to Core ML?").font(.headline)
        Text("Usually a minute or two, plus any download. It only has to be done once.").foregroundStyle(.secondary)
      }
      GroupBox {
        VStack(alignment: .leading, spacing: 10) {
          Requirement(state: hasModel ? .met : .download, title: "Model",
                      detail: hasModel ? "Already on this Mac" : "Will be downloaded, \(model.bytes.formatted(.byteCount(style: .file)))")
          Divider()
          Requirement(state: hasTools ? .met : .download, title: "Conversion tools",
                      detail: hasTools ? "coremltools is installed" : toolsDetail)
          Divider()
          Requirement(state: hasSpace ? .met : .missing, title: "Free space",
                      detail: free.map { "Needs \(size) while converting, \($0.formatted(.byteCount(style: .file))) free" } ?? "Needs \(size) while converting")
        }
        .padding(6)
        .frame(maxWidth: .infinity, alignment: .leading)
      }
      Text("If it can't run on this Mac's Neural Engine, nothing is installed.")
        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
      if let blocked { Text(blocked).foregroundStyle(.red) }
      HStack {
        Button("Back") { confirming = false }
        Spacer()
        Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
        Button(hasTools ? "Convert" : "Install Tools and Convert") { install(model) }
          .keyboardShortcut(.defaultAction)
          .disabled(!hasSpace || blocked != nil)
      }
    }
  }

  private func chooseFolder(_ message: LocalizedStringResource) -> URL? {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.canCreateDirectories = true
    panel.message = String(app: message)
    return panel.runModal() == .OK ? panel.url : nil
  }

  private func chooseParent() {
    if let url = chooseFolder("Choose where to put the model. It gets a folder of its own there.") { parent = url }
  }

  private func chooseExisting() {
    guard let url = chooseFolder("Choose a converted model (a folder with graph.json, and weights.safetensors or neural.mlmodelc)") else { return }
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

/// One line of what an install needs.
private struct Requirement: View {
  enum State { case met, download, missing }
  let state: State
  let title: LocalizedStringKey
  let detail: LocalizedStringKey

  var body: some View {
    Label {
      VStack(alignment: .leading, spacing: 2) {
        Text(title)
        Text(detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
      }
    } icon: {
      switch state {
      case .met: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green).accessibilityLabel("Ready")
      case .download: Image(systemName: "arrow.down.circle").foregroundStyle(.blue).accessibilityLabel("Will be downloaded")
      case .missing: Image(systemName: "xmark.circle.fill").foregroundStyle(.red).accessibilityLabel("Not met")
      }
    }
  }
}
