# Mac, iPhone and CarPlay apps

What the screen should say and how to arrange it is in [design.md](design.md).

- Read the current [Human Interface Guidelines](https://developer.apple.com/design/human-interface-guidelines/) before placing a control. Don't go by memory: it is older than macOS 26 and iOS 26.
- Look at how Apple's own apps, such as Settings, Mail and Files, do the same thing today.
- Use SwiftUI's components. Don't draw your own or go to AppKit or UIKit for something SwiftUI has. CarPlay is the exception: it only takes CarPlay's templates.
- Don't fall back to the look of old macOS versions such as Catalina.
- Search for an existing solution before writing a long one.
- Leave navigation, gestures, windows and notifications as the system has them. If what we want clashes with that, say so and propose another design.
- For something Apple has no pattern for, use the closest thing in Apple's own apps.
- What needs a newer system than macOS 15 or iOS 18 goes behind `#available`, with something that works on the older one.
