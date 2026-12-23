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

/// The converted models on this Mac, and downloading more.
@MainActor
@Observable
final class ModelStore {
  enum Work: Equatable {
    case downloading(Double)
    case converting
  }

  nonisolated static let directory = URL.applicationSupportDirectory.appending(path: "Bamyanggang/models")
  static func path(_ model: CatalogModel) -> String { directory.appending(path: model.id).path }

  private(set) var installed: Set<String> = []
  private(set) var work: [String: Work] = [:]
  private(set) var failures: [String: String] = [:]
  private var tasks: [String: Task<Void, Never>] = [:]

  init() { refresh() }

  func refresh() {
    installed = Set(CatalogModel.all.map(\.id).filter { Self.isModel(Self.directory.appending(path: $0).path) })
  }

  nonisolated static func isModel(_ path: String) -> Bool {
    ["graph.json", "weights.safetensors"].allSatisfy { FileManager.default.fileExists(atPath: "\(path)/\($0)") }
  }

  /// The name a model folder gives itself, else the folder's.
  static func name(of path: String) -> String {
    let url = URL(fileURLWithPath: path)
    return (try? GraphSpec.load(from: url))?.metadata.modelName ?? url.lastPathComponent
  }

  func download(_ model: CatalogModel, then done: @escaping @MainActor () -> Void) {
    guard work[model.id] == nil else { return }
    work[model.id] = .downloading(0)
    failures[model.id] = nil
    tasks[model.id] = Task {
      do {
        let progress = DownloadProgress { fraction in
          Task { @MainActor in if case .downloading = self.work[model.id] { self.work[model.id] = .downloading(fraction) } }
        }
        let (file, response) = try await URLSession.shared.download(from: model.url, delegate: progress)
        defer { try? FileManager.default.removeItem(at: file) }
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else { throw ModelError("Hugging Face answered \(code).") }
        work[model.id] = .converting
        try await Task.detached { try Self.install(model, from: file) }.value
        refresh()
        done()
      } catch where Task.isCancelled || (error as? URLError)?.code == .cancelled {
        // stopped by the user
      } catch {
        failures[model.id] = error.localizedDescription
      }
      work[model.id] = nil
      tasks[model.id] = nil
    }
  }

  func cancel(_ model: CatalogModel) { tasks[model.id]?.cancel() }

  func delete(_ model: CatalogModel) {
    do { try FileManager.default.removeItem(atPath: Self.path(model)) } catch { failures[model.id] = error.localizedDescription }
    refresh()
  }

  /// Checks the download and converts it beside its place, so a model folder is always a whole model.
  nonisolated private static func install(_ model: CatalogModel, from file: URL) throws {
    guard try sha256(file) == model.sha256 else { throw ModelError("The download is not the expected file; nothing was installed.") }
    let fm = FileManager.default
    let partial = directory.appending(path: "\(model.id).partial"), place = directory.appending(path: model.id)
    try? fm.removeItem(at: partial)
    try fm.createDirectory(at: partial, withIntermediateDirectories: true)
    do {
      try ONNXConverter.convert(file, to: partial, name: model.name)
      try? fm.removeItem(at: place)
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
