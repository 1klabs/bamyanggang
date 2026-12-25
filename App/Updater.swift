import AppKit
import CryptoKit
import Foundation
import Observation
import Security

/// Replaces this app with a newer build from GitHub, as ../inaba's selfupdate does: a release or pre-release from
/// the repository's releases, or the last nightly build, which is an Actions artifact and so is fetched with the
/// gh CLI. The builds are disk images named by .github/workflows/build.yml.
@MainActor
@Observable
final class Updater {
  nonisolated static let repo = "1klabs/bamyanggang"
  /// The hours the automatic check may be set to; 0 is off.
  static let checkHours = [0, 1, 6, 24, 168]

  /// build.yml's name for a build: the release's asset, or the nightly's artifact, with .dmg.
  nonisolated static func assetName(_ label: String) -> String { "bamyanggang-app_\(label)_darwin_arm64" }

  enum Channel: String, CaseIterable, Identifiable, Sendable {
    case release
    case preRelease = "pre-release"
    case nightly

    var id: String { rawValue }
    var name: String {
      switch self {
      case .release: "Release"
      case .preRelease: "Pre-release"
      case .nightly: "Nightly"
      }
    }

    /// The channel a version came from: nightly-…, a tag with a dash (v1.2.0-rc.1), or else a release.
    static func of(_ version: String) -> Channel {
      if version.hasPrefix("nightly-") { return .nightly }
      if version.hasPrefix("v") && version.contains("-") { return .preRelease }
      return .release
    }
  }

  /// One build a channel offers.
  struct Build: Sendable {
    /// The tag, or for a nightly "nightly <commit>", which is all a nightly is known by beforehand.
    var version: String
    /// A nightly's full commit; empty for releases.
    var commit = ""
    /// The disk image's file name.
    var asset: String
    /// A release's disk image and its SHA256SUMS.
    var url: URL?
    var sums: URL?
    /// A nightly's run, which gh downloads the artifact from.
    var runID = 0

    /// Whether the running version is this build.
    func isCurrent(_ running: String) -> Bool {
      if !commit.isEmpty {
        // nightly-20261222-3eb4834: the last part is the commit.
        guard running.hasPrefix("nightly-"), let sha = running.split(separator: "-").last, sha.count >= 4 else { return false }
        return commit.hasPrefix(sha)
      }
      return running == version
    }
  }

  /// What the running build is: its tag or nightly-<date>-<commit>, "" for one built by hand.
  let version = Bundle.main.object(forInfoDictionaryKey: "BamyanggangVersion") as? String ?? ""
  var channel: Channel {
    didSet {
      UserDefaults.standard.set(channel.rawValue, forKey: "updateChannel")
      found = nil
      said = ""
    }
  }
  var checkEvery: Int {
    didSet { UserDefaults.standard.set(checkEvery, forKey: "updateCheckHours") }
  }
  private(set) var found: Build?
  private(set) var busy = false
  private(set) var said: LocalizedStringResource = ""
  private var checked = Date.distantPast

  var available: Bool { found.map { !$0.isCurrent(version) } ?? false }

  init() {
    let defaults = UserDefaults.standard
    defaults.register(defaults: ["updateCheckHours": 24])
    channel = defaults.string(forKey: "updateChannel").flatMap(Channel.init) ?? .of(version)
    checkEvery = defaults.integer(forKey: "updateCheckHours")
    Task { await automatically() }
  }

  /// The automatic check: at launch, then every checkEvery hours. It only finds the build, which the menu and
  /// Settings then offer. A nightly is left alone: it is fetched with the user's gh sign-in, asked for each time.
  private func automatically() async {
    while true {
      if checkEvery > 0, channel != .nightly, !busy, Date.now.timeIntervalSince(checked) >= Double(checkEvery) * 3600 {
        await check()
      }
      try? await Task.sleep(for: .seconds(600))
    }
  }

  func check() async {
    busy = true
    defer { busy = false }
    let channel = channel
    do {
      let b = try await Task.detached { try await Self.latest(channel) }.value
      found = b
      said = b.isCurrent(version) ? "\(version) is the newest." : version.isEmpty ? "\(b.version) is out; this is a build of your own." : "\(b.version) is out; this is \(version)."
    } catch {
      found = nil
      said = "\(error.localizedDescription)"
    }
    checked = .now
  }

  /// Installs the found build in place of this app and opens it. The server stops with this one; the new one
  /// starts it again when it is set to start at launch.
  func install() async {
    guard let b = found else { return }
    busy = true
    defer { busy = false }
    let bundle = Bundle.main.bundleURL
    do {
      try await Task.detached { try await Self.put(b, at: bundle) }.value
      said = "Updated to \(b.version); restarting…"
      Self.relaunch(bundle)
    } catch {
      said = "\(error.localizedDescription)"
    }
  }

  // MARK: - Finding

  nonisolated static func latest(_ channel: Channel) async throws -> Build {
    channel == .nightly ? try nightly() : try await release(pre: channel == .preRelease)
  }

  private struct Release: Decodable {
    struct Asset: Decodable {
      let name: String
      let browser_download_url: URL
    }
    let tag_name: String
    let draft: Bool
    let prerelease: Bool
    let published_at: Date?
    let assets: [Asset]
  }

  /// The newest release, pre-releases too when pre is set. GitHub lists them by creation, which is not always
  /// the order they came out in.
  nonisolated private static func pick(_ list: [Release], pre: Bool) -> Release? {
    list.filter { !$0.draft && (pre || !$0.prerelease) }
      .max { ($0.published_at ?? .distantPast) < ($1.published_at ?? .distantPast) }
  }

  nonisolated private static func release(pre: Bool) async throws -> Build {
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    let list = try decoder.decode([Release].self, from: try await get(URL(string: "https://api.github.com/repos/\(repo)/releases?per_page=50")!))
    guard let r = pick(list, pre: pre) else {
      throw UpdateError(!pre && pick(list, pre: true) != nil ? "There is no release yet, only pre-releases." : "There are no releases yet.")
    }
    let name = assetName(r.tag_name) + ".dmg"
    guard let url = r.assets.first(where: { $0.name == name })?.browser_download_url else {
      throw UpdateError("\(r.tag_name) has no \(name).")
    }
    return Build(version: r.tag_name, asset: name, url: url, sums: r.assets.first { $0.name == "SHA256SUMS" }?.browser_download_url)
  }

  private struct Artifacts: Decodable {
    struct Artifact: Decodable {
      struct Run: Decodable {
        let id: Int
        let repository_id: Int
        let head_repository_id: Int?
        let head_branch: String?
        let head_sha: String
      }
      let name: String
      let expired: Bool
      let created_at: Date
      let workflow_run: Run
    }
    let artifacts: [Artifact]
  }

  nonisolated private static func nightly() throws -> Build {
    let name = assetName("nightly")
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    let list = try decoder.decode(Artifacts.self, from: try gh("api", "repos/\(repo)/actions/artifacts?per_page=100&name=\(name)")).artifacts
    // Built from this repository's main: a fork's main has the same branch name, so the run's head repository must be this one.
    let a = list.filter {
      $0.name == name && !$0.expired && $0.workflow_run.head_branch == "main" && $0.workflow_run.head_repository_id == $0.workflow_run.repository_id
    }.max { $0.created_at < $1.created_at }
    guard let a else { throw UpdateError("There is no nightly build right now (they expire after 90 days).") }
    let sha = a.workflow_run.head_sha
    return Build(version: "nightly \(sha.prefix(7))", commit: sha, asset: name + ".dmg", runID: a.workflow_run.id)
  }

  // MARK: - Installing

  /// Downloads the build's disk image into dir.
  nonisolated private static func fetch(_ b: Build, into dir: URL) async throws -> URL {
    let dest = dir.appending(path: b.asset)
    if b.runID != 0 {
      // gh unpacks the artifact's zip, which holds the disk image the build made.
      try gh("run", "download", String(b.runID), "-R", repo, "-n", assetName("nightly"), "-D", dir.path)
      return dest
    }
    // shortcut: SHA256SUMS is unsigned and comes from the same release, so this catches a corrupt download, not a
    // tampered release; put() checking the app's signature is what keeps out another's app.
    guard let url = b.url, let sums = b.sums else { throw UpdateError("\(b.version) has no SHA256SUMS to check the download against.") }
    guard let want = sum(for: b.asset, in: String(decoding: try await get(sums), as: UTF8.self)) else {
      throw UpdateError("SHA256SUMS of \(b.version) does not list \(b.asset).")
    }
    let data = try await get(url)
    guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == want else {
      throw UpdateError("\(b.asset) does not match its SHA256SUMS entry; nothing was changed.")
    }
    try data.write(to: dest)
    return dest
  }

  /// name's hash in a sha256sum listing.
  nonisolated static func sum(for name: String, in list: String) -> String? {
    for line in list.split(separator: "\n") {
      let f = line.split(separator: " ")
      if f.count == 2, f[1].trimmingPrefix("*") == name, f[0].count == 64 { return f[0].lowercased() }
    }
    return nil
  }

  /// Fetches the build, checks that it is this app signed by the same team, and puts it in place of the app at
  /// bundle. The running app keeps running from memory until it quits.
  nonisolated private static func put(_ b: Build, at bundle: URL) async throws {
    let fm = FileManager.default
    let parent = bundle.deletingLastPathComponent()
    // macOS runs an app opened from Downloads off a read-only copy (App Translocation); its disk image is read-only too.
    guard !bundle.path.contains("/AppTranslocation/"), fm.isWritableFile(atPath: parent.path) else {
      throw UpdateError("Move Bamyanggang to Applications to update it.")
    }
    let tmp = fm.temporaryDirectory.appending(path: "bamyanggang-update-\(UUID().uuidString)")
    try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: tmp) }
    let dmg = try await fetch(b, into: tmp)

    // Opened read-only and out of Finder's sight, and closed once the app is copied out.
    let mnt = tmp.appending(path: "mnt")
    try run("/usr/bin/hdiutil", ["attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", mnt.path, dmg.path])
    defer { _ = try? run("/usr/bin/hdiutil", ["detach", "-force", mnt.path]) }
    let apps = try fm.contentsOfDirectory(at: mnt, includingPropertiesForKeys: nil).filter { $0.pathExtension == "app" }
    guard apps.count == 1, let app = apps.first else { throw UpdateError("\(b.asset) holds no app; nothing was changed.") }
    let id = Bundle(url: app)?.bundleIdentifier
    guard id == Bundle.main.bundleIdentifier else {
      throw UpdateError("\(b.asset) is not Bamyanggang (\(id ?? "no bundle id")); nothing was changed.")
    }
    // Signed by the team that signed this app; one built by hand (ad hoc) takes any valid signature.
    let theirs = try team(of: app)
    if let mine = try? team(of: bundle, validate: false), theirs != mine {
      throw UpdateError("\(b.asset) is signed by \(theirs ?? "no team"), not \(mine); nothing was changed.")
    }

    // Copied beside the old one first, so the swap is two renames on one disk.
    let next = parent.appending(path: bundle.lastPathComponent + ".new")
    let old = parent.appending(path: bundle.lastPathComponent + ".old")
    try? fm.removeItem(at: next)
    try? fm.removeItem(at: old)
    do { try run("/usr/bin/ditto", [app.path, next.path]) } catch {
      try? fm.removeItem(at: next)
      throw error
    }
    do { try fm.moveItem(at: bundle, to: old) } catch {
      try? fm.removeItem(at: next)
      throw error
    }
    do { try fm.moveItem(at: next, to: bundle) } catch {
      try? fm.moveItem(at: old, to: bundle)
      throw error
    }
    try? fm.removeItem(at: old)
  }

  /// The team that signed the app at url, nil when it is signed ad hoc; with validate, throws unless the
  /// signature holds for all of it.
  nonisolated static func team(of url: URL, validate: Bool = true) throws -> String? {
    var code: SecStaticCode?
    guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else {
      throw UpdateError("\(url.lastPathComponent) is not signed; nothing was changed.")
    }
    if validate {
      let flags = SecCSFlags(rawValue: kSecCSCheckAllArchitectures | kSecCSCheckNestedCode | kSecCSStrictValidate)
      guard SecStaticCodeCheckValidity(code, flags, nil) == errSecSuccess else {
        throw UpdateError("\(url.lastPathComponent)'s signature does not hold; nothing was changed.")
      }
    }
    var info: CFDictionary?
    SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info)
    return (info as? [String: Any])?[kSecCodeInfoTeamIdentifier as String] as? String
  }

  /// Opens the app at bundle once this process has quit.
  private static func relaunch(_ bundle: URL) {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/bin/sh")
    p.arguments = ["-c", "while kill -0 \(ProcessInfo.processInfo.processIdentifier) 2>/dev/null; do sleep 0.2; done; open \"$0\"", bundle.path]
    try? p.run()
    NSApp.terminate(nil)
  }

  // MARK: - Tools

  nonisolated private static func get(_ url: URL) async throws -> Data {
    var req = URLRequest(url: url)
    req.setValue("bamyanggang-update", forHTTPHeaderField: "User-Agent")
    if url.host == "api.github.com" { req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept") }
    let (data, res) = try await URLSession.shared.data(for: req)
    let code = (res as? HTTPURLResponse)?.statusCode ?? 0
    guard code == 200 else { throw UpdateError("GitHub answered \(code) for \(url.absoluteString).") }
    return data
  }

  /// gh, where Homebrew puts it: an app opened from Finder has none of the shell's PATH.
  @discardableResult
  nonisolated private static func gh(_ args: String...) throws -> Data {
    guard let gh = ["/opt/homebrew/bin/gh", "/usr/local/bin/gh"].first(where: FileManager.default.isExecutableFile) else {
      throw UpdateError("Nightly builds are GitHub Actions artifacts, which only signed-in users can download: install the gh CLI (brew install gh) and run gh auth login.")
    }
    do { return try run(gh, args) } catch {
      throw UpdateError("\(error.localizedDescription) (is gh signed in? gh auth status)")
    }
  }

  @discardableResult
  nonisolated private static func run(_ tool: String, _ args: [String]) throws -> Data {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: tool)
    p.arguments = args
    let out = Pipe(), err = Pipe()
    p.standardOutput = out
    p.standardError = err
    try p.run()
    // shortcut: stdout is read to its end before stderr, which holds if a tool writes less than a pipe's 64 KB there.
    let data = out.fileHandleForReading.readDataToEndOfFile()
    let msg = err.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    guard p.terminationStatus == 0 else {
      let said = String(decoding: msg, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
      throw UpdateError("\((tool as NSString).lastPathComponent) failed: \(said)")
    }
    return data
  }
}

struct UpdateError: LocalizedError {
  let errorDescription: String?
  init(_ message: LocalizedStringResource) { errorDescription = String(app: message) }
}
