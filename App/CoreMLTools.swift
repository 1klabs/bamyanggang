import CryptoKit
import Foundation

/// coremltools, for tools/coreml/convert.py (in the app's resources), in a folder of its own. It runs on Homebrew's Python if there is one
/// it supports, and on a Python downloaded into the same folder if not. Nothing outside the folder is changed.
enum CoreMLTools {
  static let directory = URL.applicationSupportDirectory.appending(path: "Bamyanggang/coreml-tools")

  /// Homebrew's Python, of the versions requirements.txt has builds for. The opt path stays when Homebrew updates it.
  static var homebrewPython: (version: String, url: URL)? {
    ["3.13", "3.12"].lazy.map { ($0, URL(filePath: "/opt/homebrew/opt/python@\($0)/bin/python\($0)")) }
      .first { FileManager.default.isExecutableFile(atPath: $0.1.path) }
  }

  /// on disk; the downloads are smaller
  static var bytes: Int64 { homebrewPython == nil ? 150_000_000 : 85_000_000 }

  private static let scripts = Bundle.main.resourceURL!.appending(path: "coreml")
  private static let requirements = scripts.appending(path: "requirements.txt")
  private static let python = directory.appending(path: "venv/bin/python")
  /// A copy of the requirements, written last: a stopped install, or an older one, is done again.
  private static let marker = directory.appending(path: "installed.txt")

  private static let ownPython = (
    url: URL(string: "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz")!,
    sha256: "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8")

  static var isInstalled: Bool {
    guard let have = try? Data(contentsOf: marker), let want = try? Data(contentsOf: requirements) else { return false }
    return have == want && FileManager.default.isExecutableFile(atPath: python.path)
  }

  static func install() async throws {
    let fm = FileManager.default
    if fm.fileExists(atPath: directory.path) { try fm.removeItem(at: directory) }
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)

    let base: URL
    if let homebrewPython { base = homebrewPython.url } else { base = try await downloadPython() }
    try await run(base, ["-I", "-m", "venv", directory.appending(path: "venv").path])
    try await run(python, ["-I", "-m", "pip", "--isolated", "install", "--no-cache-dir", "--no-compile", "--disable-pip-version-check",
                           "--require-hashes", "--only-binary", ":all:", "-r", requirements.path])
    try fm.copyItem(at: requirements, to: marker)
  }

  private static func downloadPython() async throws -> URL {
    let (archive, response) = try await URLSession.shared.download(from: ownPython.url)
    defer { try? FileManager.default.removeItem(at: archive) }
    let code = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard code == 200 else { throw ModelError("GitHub answered \(code) for Python.") }
    guard try sha256(archive) == ownPython.sha256 else { throw ModelError("The Python download is not the expected file; it was not used.") }
    try await run(URL(filePath: "/usr/bin/tar"), ["-xzf", archive.path, "-C", directory.path])
    return directory.appending(path: "python/bin/python3.13")
  }

  /// An fp16 model folder to a Core ML package.
  static func convert(_ model: URL, to package: URL, extraFlags: [String] = []) async throws {
    try await run(python, ["-IB", scripts.appending(path: "convert.py").path, model.path, package.path] + extraFlags)
  }

  /// Runs a tool to its end, or until the task is cancelled. Its last words are the error.
  private static func run(_ tool: URL, _ arguments: [String]) async throws {
    try Task.checkCancellation()
    let log = FileManager.default.temporaryDirectory.appending(path: "bamyanggang-\(UUID().uuidString).log")
    try Data().write(to: log)
    defer { try? FileManager.default.removeItem(at: log) }
    let output = try FileHandle(forWritingTo: log)
    defer { try? output.close() }

    let process = Process()
    process.executableURL = tool
    process.arguments = arguments
    process.standardInput = FileHandle.nullDevice
    process.standardOutput = output
    process.standardError = output
    try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
        process.terminationHandler = { _ in done.resume() }
        do {
          try process.run()
          if Task.isCancelled { process.terminate() }
        } catch {
          process.terminationHandler = nil
          done.resume(throwing: error)
        }
      }
    } onCancel: {
      if process.isRunning { process.terminate() }
    }
    try Task.checkCancellation()
    guard process.terminationStatus == 0 else {
      let said = String(decoding: (try? Data(contentsOf: log)) ?? Data(), as: UTF8.self).split(whereSeparator: \.isNewline).suffix(3)
      throw ModelError("\(tool.lastPathComponent) failed: \(said.joined(separator: "\n"))")
    }
  }

  static func sha256(_ file: URL) throws -> String {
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
