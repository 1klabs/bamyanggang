import AppKit
import CoreML
import Foundation
import Observation
import BamyanggangCore

/// A big model comma published as ONNX (huggingface.co/commaai/openpilot_driving_models), or one sunnypilot published
/// only compiled whose architecture is that of one of comma's. To add one of comma's: check it with
/// tools/make_reference.py and the reference test. One of sunnypilot's: with `bamyanggang import`, which checks it
/// against the artifact's own step. Then list it here, newest first.
struct CatalogModel: Identifiable, Sendable {
  let id: String
  let name: String
  let released: String
  /// its folder there: the end of the model_checkpoint
  let checkpoint: String
  /// of the ONNX; of the compiled model for sunnypilot's
  let sha256: String
  /// everything downloaded to install it
  let bytes: Int64
  /// tools/coreml/convert.py and NeuralModel know its graph
  var worksWithCoreML = false
  var source = Source.comma

  enum Source: Sendable {
    case comma
    /// sunnypilot's compiled model, taken apart by `base`, the model of the same architecture, and base's compiled
    /// model (ArtifactConverter). `bypass` takes the parts base has and this model doesn't out of base's graph.
    case sunnypilot(artifact: Download, base: CatalogModel.ID, baseArtifact: Download, bypass: [String: String] = [:])
  }

  struct Download: Sendable {
    let url: URL, sha256: String, bytes: Int64
  }

  var url: URL {
    if case .sunnypilot(let artifact, _, _, _) = source { return artifact.url }
    return URL(string: "https://huggingface.co/commaai/openpilot_driving_models/resolve/main/\(checkpoint)/big_driving_supercombo.onnx")!
  }

  var isSunnypilot: Bool { if case .sunnypilot = source { true } else { false } }

  private static func sunnypilot(_ folder: String, _ file: String) -> URL {
    URL(string: "https://huggingface.co/datasets/sunnypilot/sunnypilot_models_v1/resolve/main/models/recompiled1/\(folder)/\(file)")!
  }

  /// Impala v1.2 as sunnypilot compiled it: the place of each of its weights
  private static let impala12Artifact = Download(
    url: sunnypilot("model-Impala%20Model%20v1.2%20%28December%2016%2C%202026%29-939", "driving_impala_model_v1_2_december_16_2026_tinygrad.pkl"),
    sha256: "d0b937a882c2a5f544d9045c3b25c0c2d4bbe3c712848bcc9dc62137ef5b4b96", bytes: 793754709)
  /// sunnypilot's downloads, and Impala v1.2's ONNX if it isn't installed
  private static let impala12Downloads: Int64 = 793754709 + 764143646

  static let all: [CatalogModel] = [
    CatalogModel(id: "ass-driving-1.4", name: "Ass Driving Model v1.4", released: "December 27, 2026",
                 checkpoint: "56c5e15a-5353-40b0-b977-5932e19fa59b/9180",
                 sha256: "574d846bbcc2bdb503c8bf8b1f45b7283ebc3d914eba1059e1659bc90a461044", bytes: 793754708 + impala12Downloads,
                 worksWithCoreML: true,
                 source: .sunnypilot(artifact: Download(url: sunnypilot("model-Ass%20Driving%20Model%20v1.4%20%28December%2027%2C%202026%29-955",
                                                          "driving_ass_driving_model_v1_4_december_27_2026_tinygrad.pkl"),
                                                         sha256: "574d846bbcc2bdb503c8bf8b1f45b7283ebc3d914eba1059e1659bc90a461044", bytes: 793754708),
                                     base: "impala-1.2", baseArtifact: impala12Artifact)),
    CatalogModel(id: "ass-driving", name: "Ass Driving Model", released: "December 18, 2026",
                 checkpoint: "600e037a-6db3-435b-acf9-9de760b673f3/192",
                 sha256: "f6be0811cf86ed2c23cd769b8af11ef48b433b305266ff3cfe0d6f877fca39a1", bytes: 793754707 + impala12Downloads,
                 worksWithCoreML: true,
                 source: .sunnypilot(artifact: Download(url: sunnypilot("model-Ass%20Driving%20Model%20%28December%2018%2C%202026%29-949",
                                                          "driving_ass_driving_model_december_18_2026_tinygrad.pkl"),
                                                         sha256: "f6be0811cf86ed2c23cd769b8af11ef48b433b305266ff3cfe0d6f877fca39a1", bytes: 793754707),
                                     base: "impala-1.2", baseArtifact: impala12Artifact)),
    CatalogModel(id: "impala-1.3", name: "Impala Model v1.3", released: "December 17, 2026",
                 checkpoint: "7b28765f-05db-4829-9f83-ad42645e1906/24576",
                 sha256: "3ca8a674f00885aa29f0123931843338957b5699567880f345e435ab1fcbf466", bytes: 793723221 + impala12Downloads,
                 source: .sunnypilot(artifact: Download(url: sunnypilot("model-Impala%20Model%20v1.3%20%28December%2017%2C%202026%29-942",
                                                          "driving_impala_model_v1_3_december_17_2026_tinygrad.pkl"),
                                                         sha256: "3ca8a674f00885aa29f0123931843338957b5699567880f345e435ab1fcbf466", bytes: 793723221),
                                     base: "impala-1.2", baseArtifact: impala12Artifact,
                                     // no norm on the vision features or before the heads
                                     bypass: ["add_36": "view_39", "layer_norm_50": "select_2", "layer_norm_76": "select_5",
                                              "layer_norm_102": "select_8"])),
    CatalogModel(id: "impala-1.2", name: "Impala Model v1.2", released: "December 16, 2026",
                 checkpoint: "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576",
                 sha256: "1c0b59d6b9e5a499cf491bdd7020303f30bd2b022a5fba68ca57d42f4cb2627d", bytes: 764143646, worksWithCoreML: true),
    CatalogModel(id: "impala-1.1", name: "Impala Model v1.1", released: "December 14, 2026",
                 checkpoint: "3b61cf0d-354e-4e73-b2a1-2abb5df26500/24576",
                 sha256: "d7767e9228fd795b4221a40d35812819a9bb139917e2030064e9205d3b2572a9", bytes: 766140256, worksWithCoreML: true),
    CatalogModel(id: "impala", name: "Impala Model", released: "December 08, 2026",
                 checkpoint: "c5a2b4de-7dd6-407d-bb01-051c67e1716e/24576",
                 sha256: "4372a461bf5f28e4b85d9e9c9606f7c4d20430e195e4bba87b3db7d76c1f776d", bytes: 766137036, worksWithCoreML: true),
    CatalogModel(id: "springbock", name: "Springbock Model", released: "December 08, 2026",
                 checkpoint: "96459b27-133d-440c-9c50-3eb0f95bcb58/32768",
                 sha256: "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432", bytes: 766137036, worksWithCoreML: true),
    CatalogModel(id: "behavior-conditioning", name: "Behavior Conditioning Model", released: "December 08, 2026",
                 checkpoint: "2830994e-d7c2-4b46-83df-48d01d2efcd3/24576",
                 sha256: "ef60867c007aae2da342f84fb5689e2801a1ff9affacecb32acd9f0a89614332", bytes: 767337190, worksWithCoreML: true),
    CatalogModel(id: "warthog", name: "Warthog Model", released: "December 02, 2026",
                 checkpoint: "f835f455-7196-4230-b07e-b2108db6ffb5/24576",
                 sha256: "4eca9a8288968bf0a7d2e0d783b2d4cf02438ed189b06d25380872f06ec7c772", bytes: 766224136, worksWithCoreML: true),
    CatalogModel(id: "fairy-tale-1.1", name: "Fairy Tale Model v1.1", released: "November 20, 2026",
                 checkpoint: "3f1a78e6-9a79-4d85-b796-1cd573bd5a3a/32768",
                 sha256: "be6030a8b0c6a5a0d8b77675c6f1bd652ccfc32c818fbb914b2bc4a8799345b7", bytes: 766137036, worksWithCoreML: true),
    CatalogModel(id: "fairy-tale", name: "Fairy Tale Model", released: "November 18, 2026",
                 checkpoint: "e0623b24-06b0-46e7-9f2b-79d38cfea203/32768",
                 sha256: "bc125a9af33033ded89ac1886e27dbbe296da285275b2eb8fc0b5edb35b56c41", bytes: 766137036, worksWithCoreML: true),
    CatalogModel(id: "light-speed-2", name: "Light Speed 2", released: "November 04, 2026",
                 checkpoint: "ea2f516f-f758-42be-a245-913bb818a64f/32768",
                 sha256: "909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8", bytes: 768749892, worksWithCoreML: true),
    CatalogModel(id: "light-speed", name: "Light Speed Model", released: "October 29, 2026",
                 checkpoint: "f22b8b34-0983-4185-a453-a87b73798d61/16384",
                 sha256: "6274eb4a3f3eb7ad1ab341d222bbba2ba709b06645dbbd15ac4971d6cb22ab21", bytes: 792305602, worksWithCoreML: true),
    CatalogModel(id: "flip-flop", name: "Flip Flop Model", released: "October 23, 2026",
                 checkpoint: "1365126a-e71e-4778-be00-8ab92dc82c09/12864",
                 sha256: "35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199", bytes: 768750198, worksWithCoreML: true),
    CatalogModel(id: "train-track", name: "Train Track Model", released: "October 16, 2026",
                 checkpoint: "6b5b705f-4a05-4f30-9c37-9c51b8dc5ffc/12800",
                 sha256: "ceb38c593005b3338aee4ca057d5ad9ee64c58f8fdba0b41641a9d4cc6c36e36", bytes: 792467570, worksWithCoreML: true),
    CatalogModel(id: "mountain-dew", name: "Mountain Dew Model", released: "October 10, 2026",
                 checkpoint: "8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864",
                 sha256: "87fe86ca0813c099efddf9173ba503be2e40ea4c5362c36812a44141f4cb07d4", bytes: 792430559, worksWithCoreML: true),
    CatalogModel(id: "cinque-terre-2", name: "Cinque Terre Model v2", released: "September 08, 2026",
                 checkpoint: "1a421175-db71-4e3d-9d62-e2166421b02b/12864",
                 sha256: "c7b300083b8dd6ce17545ef52edb6b577e3a805e6372f9f9343090604690242f", bytes: 766320181),
  ]
}

/// A model set up on this Mac: a converted model's folder.
struct ModelProfile: Identifiable, Codable, Hashable, Sendable {
  var id = UUID()
  var name: String
  var path: String
  var checkpoint: String
  var quantization = Quantization.none
  /// The CatalogModel it was installed from; nil for a folder of the user's own, which is never deleted.
  var catalogID: String?
  /// Converted to Core ML. Optional: profiles saved before v0.2.0 don't have it.
  var usesCoreML: Bool?

  /// What it was installed as; the folder has the last word (ModelStore.mode).
  var installedAs: ModelMode { usesCoreML == true ? .neuralEngine : quantization == .int8 ? .int8 : .fp16 }

  var isReady: Bool { ModelStore.isModel(path) }
}

extension ModelMode {
  /// Each way of holding a model's weights has a folder of its own: impala-1.2, impala-1.2-int8, impala-1.2-coreml.
  var folderSuffix: String {
    switch self {
    case .fp16: ""
    case .int8: "-int8"
    case .neuralEngine: "-coreml"
    }
  }

  var label: String {
    switch self {
    case .fp16: "FP16"
    case .int8: "INT8"
    case .neuralEngine: "Neural Engine"
    }
  }

  var explanation: String {
    switch self {
    case .fp16: String(app: "The model as comma made it, on the GPU.")
    case .int8: String(app: "8-bit weights on the GPU: half the size, slightly different outputs.")
    case .neuralEngine: String(app: "A fraction of the GPU's power, and about as exact. About 22 ms a frame on an M2.")
    }
  }
}

extension Quantization {
  var label: String {
    switch self {
    case .none: String(app: "None (fp16)")
    case .int8: String(app: "8-bit (int8)")
    }
  }
}

/// The model profiles, and installing more.
@MainActor
@Observable
final class ModelStore {
  enum Work: Equatable {
    case downloading(Double)
    case converting
    // Core ML's
    case installingTools
    case convertingToCoreML
    case preparing

    var label: String {
      switch self {
      case .downloading: String(app: "Downloading…")
      case .converting: String(app: "Converting…")
      case .installingTools: String(app: "Installing the conversion tools…")
      case .convertingToCoreML: String(app: "Converting to Core ML…")
      case .preparing: String(app: "Preparing it for this Mac's Neural Engine…")
      }
    }

    var canCancel: Bool { self != .converting }
  }

  nonisolated static let directory = URL.applicationSupportDirectory.appending(path: "Bamyanggang/models")

  private(set) var profiles: [ModelProfile] = [] {
    didSet { for p in profiles where modes[p.id] == nil && p.isReady { modes[p.id] = .of(URL(fileURLWithPath: p.path)) } }
  }
  private var modes: [ModelProfile.ID: ModelMode] = [:]
  private(set) var work: [ModelProfile.ID: Work] = [:]
  private(set) var failures: [ModelProfile.ID: String] = [:]
  private var tasks: [ModelProfile.ID: Task<Void, Never>] = [:]

  // Read the live value on the main actor, including after downloads and retries.
  @ObservationIgnored var isDriving: @MainActor () -> Bool = { true }

  func installBlock(for profile: ModelProfile) -> LocalizedStringResource? {
    guard isDriving() else { return nil }
    if profile.installedAs == .neuralEngine { return "The comma is driving. Convert the model when it is parked." }
    if CatalogModel.all.contains(where: { $0.id == profile.catalogID && $0.isSunnypilot }) {
      return "The comma is driving. Install this model when it is parked."
    }
    return nil
  }

  private func checkInstall(_ profile: ModelProfile) throws {
    try Task.checkCancellation()
    if let blocked = installBlock(for: profile) { throw ModelError(blocked) }
  }

  init() {
    if let data = UserDefaults.standard.data(forKey: "modelProfiles"),
       let saved = try? JSONDecoder().decode([ModelProfile].self, from: data) { load(saved) }
  }

  private func load(_ saved: [ModelProfile]) { profiles = saved }  // in a method, so that didSet runs

  /// How the profile's model runs here.
  func mode(_ profile: ModelProfile) -> ModelMode { modes[profile.id] ?? profile.installedAs }

  /// Unfinished installs are not saved: there is nothing to run, or to resume.
  private func save() {
    let done = profiles.filter { work[$0.id] == nil && failures[$0.id] == nil }
    UserDefaults.standard.set(try? JSONEncoder().encode(done), forKey: "modelProfiles")
  }

  /// On the volume of a folder that may not exist yet.
  nonisolated static func freeSpace(at folder: URL) -> Int64? {
    var url = folder
    while !FileManager.default.fileExists(atPath: url.path), url.path != "/" { url.deleteLastPathComponent() }
    return try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage
  }

  nonisolated static func isModel(_ path: String) -> Bool {
    ModelMode.isModel(URL(fileURLWithPath: path))
  }

  func has(path: String) -> Bool { profiles.contains { $0.path == path } }

  static func folder(_ model: CatalogModel, _ mode: ModelMode, in parent: URL) -> URL {
    parent.appending(path: model.id + mode.folderSuffix)
  }

  /// One Core ML conversion at a time: they share the tools' folder, and each takes a few GB of memory.
  var isConvertingToCoreML: Bool { profiles.contains { $0.usesCoreML == true && work[$0.id] != nil } }

  /// Adds a model folder that is already converted.
  @discardableResult
  func add(folder path: String) throws -> ModelProfile {
    guard Self.isModel(path) else { throw ModelError("That folder is not a converted model: it needs graph.json, and weights.safetensors or neural.mlmodelc.") }
    if let known = profiles.first(where: { $0.path == path }) { return known }
    let url = URL(fileURLWithPath: path)
    let metadata = try GraphSpec.load(from: url).metadata
    let profile = ModelProfile(name: metadata.modelName ?? url.lastPathComponent, path: path,
                               checkpoint: metadata.modelCheckpoint, quantization: ModelMode.of(url) == .int8 ? .int8 : .none)
    profiles.append(profile)
    save()
    return profile
  }

  /// Installs a model into a folder of its own in `parent`, or uses the one already there.
  func install(_ model: CatalogModel, in parent: URL, as mode: ModelMode,
               then done: @escaping @MainActor (ModelProfile) -> Void) -> ModelProfile {
    let profile = ModelProfile(name: model.name, path: Self.folder(model, mode, in: parent).path, checkpoint: model.checkpoint,
                               quantization: mode == .int8 ? .int8 : .none, catalogID: model.id, usesCoreML: mode == .neuralEngine)
    profiles.append(profile)
    run(profile, model, then: done)
    return profile
  }

  func retry(_ profile: ModelProfile, then done: @escaping @MainActor (ModelProfile) -> Void) {
    guard let model = CatalogModel.all.first(where: { $0.id == profile.catalogID }) else { return }
    run(profile, model, then: done)
  }

  private func run(_ profile: ModelProfile, _ model: CatalogModel, then done: @escaping @MainActor (ModelProfile) -> Void) {
    guard work[profile.id] == nil else { return }
    if let blocked = installBlock(for: profile) {
      failures[profile.id] = String(app: blocked)
      return
    }
    guard profile.usesCoreML != true || !isConvertingToCoreML else {
      failures[profile.id] = String(app: "Another model is being converted to Core ML. Try again when it is done.")
      return
    }
    let id = profile.id, mode = profile.installedAs, place = URL(fileURLWithPath: profile.path)
    let report: @MainActor (Work) throws -> Void = { phase in
      try self.checkInstall(profile)
      self.work[id] = phase
    }
    work[id] = .downloading(0)
    failures[id] = nil
    tasks[id] = Task {
      do {
        try checkInstall(profile)
        if FileManager.default.fileExists(atPath: place.path) {
          guard Self.holds(place, model, mode) else {
            throw ModelError("\(place.path) already exists and is not this model. Choose another location.")
          }
        } else if mode != .fp16, case let original = Self.folder(model, .fp16, in: place.deletingLastPathComponent()),
                  Self.holds(original, model, .fp16) {
          if mode == .neuralEngine {
            try await Self.convertToCoreML(original, to: place, report: report)
          } else {
            work[id] = .converting
            try await Task.detached { try Self.install(at: place) { try Quantization.quantize(original, to: $0) } }.value
          }
        } else if model.isSunnypilot {
          let fp16 = mode == .neuralEngine ? place.appendingPathExtension(UUID().uuidString) : place
          defer { if mode == .neuralEngine { try? FileManager.default.removeItem(at: fp16) } }
          try await importFromSunnypilot(model, quantization: mode == .int8 ? .int8 : .none, to: fp16, profile: profile)
          if mode == .neuralEngine {
            try await Self.convertToCoreML(fp16, to: place, report: report)
          }
        } else {
          let progress = DownloadProgress { fraction in
            Task { @MainActor in if case .downloading = self.work[id] { self.work[id] = .downloading(fraction) } }
          }
          let (file, response) = try await URLSession.shared.download(from: model.url, delegate: progress)
          defer { try? FileManager.default.removeItem(at: file) }
          let code = (response as? HTTPURLResponse)?.statusCode ?? 0
          guard code == 200 else { throw ModelError("Hugging Face answered \(code).") }
          work[id] = .converting
          if mode == .neuralEngine {
            let original = place.appendingPathExtension("original")
            defer { try? FileManager.default.removeItem(at: original) }
            try? FileManager.default.removeItem(at: original)  // of an install that was cut short
            try await Task.detached { try Self.convert(model, .none, from: file, to: original) }.value
            try? FileManager.default.removeItem(at: file)
            try await Self.convertToCoreML(original, to: place, report: report)
          } else {
            try await Task.detached { try Self.convert(model, profile.quantization, from: file, to: place) }.value
          }
        }
        work[id] = nil
        modes[id] = .of(place)
        save()
        done(profile)
      } catch where Task.isCancelled || (error as? URLError)?.code == .cancelled {
        work[id] = nil
        profiles.removeAll { $0.id == id }
      } catch {
        work[id] = nil
        failures[id] = error.localizedDescription
      }
      tasks[id] = nil
    }
  }

  /// sunnypilot's compiled model, taken apart by its base: base's ONNX (or base, if it is installed beside it) and
  /// base's compiled model tell where each weight is. Checked against the compiled model's own step before it is installed.
  private func importFromSunnypilot(_ model: CatalogModel, quantization: Quantization, to place: URL, profile: ModelProfile) async throws {
    guard case let .sunnypilot(artifact, baseID, baseArtifact, bypass) = model.source,
          let base = CatalogModel.all.first(where: { $0.id == baseID }) else { return }
    let fm = FileManager.default, id = profile.id
    var temporary: [URL] = []
    defer { for url in temporary { try? fm.removeItem(at: url) } }
    var reference = Self.folder(base, .fp16, in: place.deletingLastPathComponent())
    let needsBase = !Self.holds(reference, base, .fp16)
    let total = Double((needsBase ? base.bytes : 0) + baseArtifact.bytes + artifact.bytes)
    var done: Int64 = 0

    func fetch(_ url: URL, bytes: Int64, sha256: String) async throws -> URL {
      try checkInstall(profile)
      let start = Double(done)
      work[id] = .downloading(start / total)
      let progress = DownloadProgress { fraction in
        Task { @MainActor in
          if case .downloading = self.work[id] { self.work[id] = .downloading((start + fraction * Double(bytes)) / total) }
        }
      }
      let (file, response) = try await URLSession.shared.download(from: url, delegate: progress)
      temporary.append(file)
      let code = (response as? HTTPURLResponse)?.statusCode ?? 0
      guard code == 200 else { throw ModelError("Hugging Face answered \(code).") }
      try checkInstall(profile)
      done += bytes
      work[id] = .converting
      guard try await Task.detached(operation: { try CoreMLTools.sha256(file) }).value == sha256 else {
        throw ModelError("The download is not the expected file; nothing was installed.")
      }
      return file
    }

    if needsBase {
      let onnx = try await fetch(base.url, bytes: base.bytes, sha256: base.sha256)
      let converted = place.appendingPathExtension(UUID().uuidString)
      temporary.append(converted)
      try await Task.detached { [converted, onnx, name = base.name] in
        try FileManager.default.createDirectory(at: converted, withIntermediateDirectories: true)
        try ONNXConverter.convert(onnx, to: converted, name: name)
        try FileManager.default.removeItem(at: onnx)
      }.value
      reference = converted
    }
    let baseCompiled = try await fetch(baseArtifact.url, bytes: baseArtifact.bytes, sha256: baseArtifact.sha256)
    let compiled = try await fetch(artifact.url, bytes: artifact.bytes, sha256: artifact.sha256)
    try checkInstall(profile)
    let fp16 = place.deletingLastPathComponent().appending(path: ".import-\(UUID().uuidString)")
    try fm.createDirectory(at: fp16, withIntermediateDirectories: true)
    temporary.append(fp16)
    try await Task.detached { [reference, name = model.name] in
      try ArtifactConverter.convert(compiled, reference: reference, referenceArtifact: baseCompiled, bypass: bypass, to: fp16, name: name)
    }.value
    // A drive can start while the files are downloading or weights are being matched.
    try checkInstall(profile)
    guard try await Task.detached(operation: { try ArtifactConverter.check(fp16, against: compiled) }).value.isEmpty else {
      throw ModelError("Its outputs don't match the ones sunnypilot compiled; nothing was installed.")
    }
    try checkInstall(profile)
    if quantization == .none {
      try fm.moveItem(at: fp16, to: place)
    } else {
      try await Task.detached { try Self.install(at: place) { try Quantization.quantize(fp16, to: $0) } }.value
    }
  }

  /// An fp16 folder to a Core ML one, checked to run on the Neural Engine.
  nonisolated private static func convertToCoreML(_ original: URL, to place: URL, report: @MainActor (Work) throws -> Void) async throws {
    let fm = FileManager.default, partial = place.appendingPathExtension("partial")
    if !CoreMLTools.isInstalled {
      try await report(.installingTools)
      try await CoreMLTools.install()
    }
    // Some chip/model combinations (e.g. base M4 + non-Impala graphs with SDPA) silently fall back to CPU (`NeuralError.tooSlow`).
    // Retry with progressively more conservative converter flags before giving up.
    let flagSets: [[String]] = [[], ["--no-sdpa"]]
    for (attempt, flags) in flagSets.enumerated() {
      try await report(.convertingToCoreML)
      try? fm.removeItem(at: partial)
      try fm.createDirectory(at: partial, withIntermediateDirectories: true)
      do {
        let package = partial.appending(path: "neural.mlpackage")
        try await CoreMLTools.convert(original, to: package, extraFlags: flags)
        let compiled = try await MLModel.compileModel(at: package)
        defer { try? fm.removeItem(at: compiled) }
        try fm.removeItem(at: package)
        try fm.moveItem(at: compiled, to: NeuralModel.file(in: partial))
        try fm.copyItem(at: original.appending(path: "graph.json"), to: partial.appending(path: "graph.json"))
        try Task.checkCancellation()
        try await report(.preparing)
        try NeuralModel.check(partial)
        try Task.checkCancellation()
        try fm.moveItem(at: partial, to: place)
        return
      } catch NeuralError.tooSlow where attempt + 1 < flagSets.count {
        try? fm.removeItem(at: partial)
        try Task.checkCancellation()
      } catch {
        try? fm.removeItem(at: partial)
        throw error
      }
    }
  }

  func cancel(_ profile: ModelProfile) { tasks[profile.id]?.cancel() }

  /// Removing the profile deletes its files too: they were installed here.
  func deletesFiles(_ profile: ModelProfile) -> Bool {
    profile.catalogID != nil && failures[profile.id] == nil && profile.isReady
  }

  func remove(_ profile: ModelProfile) {
    do {
      if deletesFiles(profile) { try FileManager.default.removeItem(atPath: profile.path) }
      failures[profile.id] = nil
      profiles.removeAll { $0.id == profile.id }
      save()
    } catch {
      NSAlert(error: error).runModal()
    }
  }

  nonisolated private static func holds(_ folder: URL, _ model: CatalogModel, _ mode: ModelMode) -> Bool {
    guard isModel(folder.path), ModelMode.of(folder) == mode,
          let checkpoint = (try? GraphSpec.load(from: folder))?.metadata.modelCheckpoint else { return false }
    // Light Speed 2's file leaves out the step after the last slash.
    return checkpoint.hasSuffix(model.checkpoint) || checkpoint.hasSuffix(model.checkpoint.split(separator: "/")[0])
  }

  nonisolated private static func convert(_ model: CatalogModel, _ quantization: Quantization, from file: URL, to place: URL) throws {
    guard try CoreMLTools.sha256(file) == model.sha256 else { throw ModelError("The download is not the expected file; nothing was installed.") }
    try install(at: place) { folder in
      guard quantization != .none else { return try ONNXConverter.convert(file, to: folder, name: model.name) }
      let original = folder.appending(path: "original")
      try FileManager.default.createDirectory(at: original, withIntermediateDirectories: true)
      try ONNXConverter.convert(file, to: original, name: model.name)
      try Quantization.quantize(original, to: folder)
      try FileManager.default.removeItem(at: original)
    }
  }

  /// Makes a model folder beside its place, so what is there is always a whole model.
  nonisolated private static func install(at place: URL, _ make: (URL) throws -> Void) throws {
    let fm = FileManager.default
    let partial = place.appendingPathExtension("partial")
    try? fm.removeItem(at: partial)
    try fm.createDirectory(at: partial, withIntermediateDirectories: true)
    do {
      try make(partial)
      try fm.moveItem(at: partial, to: place)
    } catch {
      try? fm.removeItem(at: partial)
      throw error
    }
  }
}

private final class DownloadProgress: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
  private let report: @Sendable (Double) -> Void
  private var observation: NSKeyValueObservation?
  private var last = 0.0

  init(_ report: @escaping @Sendable (Double) -> Void) { self.report = report }

  func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
    observation = task.progress.observe(\.fractionCompleted) { [weak self] progress, _ in
      guard let self, progress.fractionCompleted - last >= 0.005 else { return }
      last = progress.fractionCompleted
      report(last)
    }
  }
}

struct ModelError: LocalizedError {
  let errorDescription: String?
  init(_ message: LocalizedStringResource) { errorDescription = String(app: message) }
}
