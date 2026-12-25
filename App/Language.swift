import SwiftUI

/// The languages the app speaks. English is what the code says; Localizable.xcstrings has the others, and leaves states (Serving, Idle) and names
/// (Neural Engine) as they are.
enum Language: String, CaseIterable, Identifiable, Sendable {
  case english = "en", korean = "ko"

  var id: Self { self }

  /// in the language itself
  var name: String {
    switch self {
    case .english: "English"
    case .korean: "한국어"
    }
  }
}

/// Which of them it speaks: the one chosen in Settings › General, or the first of macOS's languages that it has. The choice is kept where macOS keeps
/// its own for an app (System Settings › General › Language & Region), so the two are one setting, which macOS reads when the app opens.
/// To follow it at once, the scenes put `locale` in their environment, and a text that is a `String` is made with `String(app:)`.
@Observable
final class LanguageSetting: Sendable {
  static let shared = LanguageSetting()
  private static let key = "AppleLanguages"

  /// nil: macOS's choice
  var chosen: Language? {
    get {
      access(keyPath: \.chosen)
      let own = UserDefaults.standard.persistentDomain(forName: Bundle.main.bundleIdentifier ?? "")?[Self.key] as? [String]
      return own.map(Self.first)
    }
    set {
      withMutation(keyPath: \.chosen) { UserDefaults.standard.set(newValue.map { [$0.rawValue] }, forKey: Self.key) }
    }
  }

  var current: Language {
    access(keyPath: \.chosen)
    return Self.first(of: UserDefaults.standard.stringArray(forKey: Self.key) ?? [])
  }

  /// macOS's own menus and panels are still in the language the app was opened in.
  var changedSinceLaunch: Bool { Bundle.main.preferredLocalizations.first != current.rawValue }

  /// the Mac's locale, in the current language
  var locale: Locale {
    var parts = Locale.Components(locale: .current)
    parts.languageComponents.languageCode = .init(current.rawValue)
    parts.languageComponents.script = nil
    return Locale(components: parts)
  }

  private static func first(of languages: [String]) -> Language {
    Bundle.preferredLocalizations(from: Language.allCases.map(\.rawValue), forPreferences: languages).first.flatMap(Language.init) ?? .english
  }
}

extension String {
  /// A text of the app in its current language. A view whose body makes one is drawn again when the language changes.
  init(app text: LocalizedStringResource) {
    var text = text
    text.locale = LanguageSetting.shared.locale
    self.init(localized: text)
  }
}
