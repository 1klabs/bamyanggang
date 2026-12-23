import AppKit
import CryptoKit
import Foundation
import Observation
import BamyanggangCore

/// A big model comma published as ONNX (huggingface.co/commaai/openpilot_driving_models). To add one: check it with
/// tools/make_reference.py and the reference test, then list it here, newest first.
struct CatalogModel: Identifiable, Sendable {
  let id: String
  let name: String
  let released: String
  /// its folder there: the end of the model_checkpoint
  let checkpoint: String
  let sha256: String
  let bytes: Int64

  var url: URL {
    URL(string: "https://huggingface.co/commaai/openpilot_driving_models/resolve/main/\(checkpoint)/big_driving_supercombo.onnx")!
  }

  static let all: [CatalogModel] = [
    CatalogModel(id: "impala-1.2", name: "Impala Model v1.2", released: "December 16, 2026",
                 checkpoint: "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576",
                 sha256: "1c0b59d6b9e5a499cf491bdd7020303f30bd2b022a5fba68ca57d42f4cb2627d", bytes: 764143646),
    CatalogModel(id: "impala-1.1", name: "Impala Model v1.1", released: "December 14, 2026",
                 checkpoint: "3b61cf0d-354e-4e73-b2a1-2abb5df26500/24576",
                 sha256: "d7767e9228fd795b4221a40d35812819a9bb139917e2030064e9205d3b2572a9", bytes: 766140256),
    CatalogModel(id: "fairy-tale-1.1", name: "Fairy Tale Model v1.1", released: "November 20, 2026",
                 checkpoint: "3f1a78e6-9a79-4d85-b796-1cd573bd5a3a/32768",
                 sha256: "be6030a8b0c6a5a0d8b77675c6f1bd652ccfc32c818fbb914b2bc4a8799345b7", bytes: 766137036),
    CatalogModel(id: "flip-flop", name: "Flip Flop Model", released: "October 23, 2026",
                 checkpoint: "1365126a-e71e-4778-be00-8ab92dc82c09/12864",
                 sha256: "35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199", bytes: 768750198),
    CatalogModel(id: "mountain-dew", name: "Mountain Dew Model", released: "October 10, 2026",
                 checkpoint: "8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864",
                 sha256: "87fe86ca0813c099efddf9173ba503be2e40ea4c5362c36812a44141f4cb07d4", bytes: 792430559),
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

  var isReady: Bool { ModelStore.isModel(path) }
}

extension ModelMode {
  var label: String {
    switch self {
    case .fp16: "FP16"
    case .int8: "INT8"
    case .neuralEngine: "Neural Engine"
    }
  }

  var explanation: String {
    switch self {
    case .fp16: "The model as comma made it, on the GPU."
    case .int8: "8-bit weights on the GPU, about half the size. The outputs differ slightly from FP16's."
    case .neuralEngine: "Runs beside the GPU, at a fraction of its power. The outputs differ slightly from FP16's. About 19 ms a frame on an M2."
    }
  }
}

extension Quantization {
  var label: String {
    switch self {
    case .none: "None (fp16)"
    case .int8: "8-bit (int8)"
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
  }

  nonisolated static let directory = URL.applicationSupportDirectory.appending(path: "Bamyanggang/models")

  private(set) var profiles: [ModelProfile] = [] {
    didSet { for p in profiles where modes[p.id] == nil && p.isReady { modes[p.id] = .of(URL(fileURLWithPath: p.path)) } }
  }
  private var modes: [ModelProfile.ID: ModelMode] = [:]
  private(set) var work: [ModelProfile.ID: Work] = [:]
  private(set) var failures: [ModelProfile.ID: String] = [:]
  private var tasks: [ModelProfile.ID: Task<Void, Never>] = [:]

  init() {
    if let data = UserDefaults.standard.data(forKey: "modelProfiles"),
       let saved = try? JSONDecoder().decode([ModelProfile].self, from: data) { load(saved) }
  }

  private func load(_ saved: [ModelProfile]) { profiles = saved }  // in a method, so that didSet runs

  /// How the profile's model runs here.
  func mode(_ profile: ModelProfile) -> ModelMode { modes[profile.id] ?? (profile.quantization == .int8 ? .int8 : .fp16) }

  /// Unfinished installs are not saved: there is nothing to run, or to resume.
  private func save() {
    let done = profiles.filter { work[$0.id] == nil && failures[$0.id] == nil }
    UserDefaults.standard.set(try? JSONEncoder().encode(done), forKey: "modelProfiles")
  }

  nonisolated static func isModel(_ path: String) -> Bool {
    ModelMode.isModel(URL(fileURLWithPath: path))
  }

  func has(path: String) -> Bool { profiles.contains { $0.path == path } }

  /// Each way of holding a model's weights has a folder of its own: impala-1.2, impala-1.2-int8.
  static func folder(_ model: CatalogModel, _ quantization: Quantization, in parent: URL) -> URL {
    parent.appending(path: quantization == .none ? model.id : "\(model.id)-\(quantization.rawValue)")
  }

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
  func install(_ model: CatalogModel, in parent: URL, quantization: Quantization,
               then done: @escaping @MainActor (ModelProfile) -> Void) -> ModelProfile {
    let profile = ModelProfile(name: model.name, path: Self.folder(model, quantization, in: parent).path, checkpoint: model.checkpoint,
                               quantization: quantization, catalogID: model.id)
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
    let id = profile.id, place = URL(fileURLWithPath: profile.path)
    work[id] = .downloading(0)
    failures[id] = nil
    tasks[id] = Task {
      do {
        if FileManager.default.fileExists(atPath: place.path) {
          guard Self.holds(place, model, profile.quantization) else {
            throw ModelError("\(place.path) already exists and is not this model. Choose another location.")
          }
        } else if profile.quantization != .none, case let original = Self.folder(model, .none, in: place.deletingLastPathComponent()),
                  Self.holds(original, model, .none) {
          work[id] = .converting
          try await Task.detached { try Self.install(at: place) { try Quantization.quantize(original, to: $0) } }.value
        } else {
          let progress = DownloadProgress { fraction in
            Task { @MainActor in if case .downloading = self.work[id] { self.work[id] = .downloading(fraction) } }
          }
          let (file, response) = try await URLSession.shared.download(from: model.url, delegate: progress)
          defer { try? FileManager.default.removeItem(at: file) }
          let code = (response as? HTTPURLResponse)?.statusCode ?? 0
          guard code == 200 else { throw ModelError("Hugging Face answered \(code).") }
          work[id] = .converting
          try await Task.detached { try Self.convert(model, profile.quantization, from: file, to: place) }.value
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

  nonisolated private static func holds(_ folder: URL, _ model: CatalogModel, _ quantization: Quantization) -> Bool {
    isModel(folder.path) && (try? GraphSpec.load(from: folder))?.metadata.modelCheckpoint.hasSuffix(model.checkpoint) == true
      && (try? Quantization.of(folder)) == quantization
  }

  nonisolated private static func convert(_ model: CatalogModel, _ quantization: Quantization, from file: URL, to place: URL) throws {
    guard try sha256(file) == model.sha256 else { throw ModelError("The download is not the expected file; nothing was installed.") }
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

  nonisolated private static func sha256(_ file: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: file)
    defer { try? handle.close() }
    var hash = SHA256()
    while try autoreleasepool(invoking: {
      guard let data = try handle.read(upToCount: 8 << 20), !data.isEmpty else { return false }
      hash.update(data: data)
      return true
    }) {}
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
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
  init(_ message: String) { errorDescription = message }
}
