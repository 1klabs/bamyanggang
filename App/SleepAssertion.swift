import IOKit.pwr_mgt

/// Keeps the Mac from idle-sleeping while the server is up. Closing the lid on battery
/// still sleeps the machine; keep it open or run clamshell on power.
final class SleepAssertion {
  private let reason: String
  private var id: IOPMAssertionID = 0

  init(reason: String) {
    self.reason = reason
  }

  deinit {
    if id != 0 { IOPMAssertionRelease(id) }
  }

  var isHeld: Bool {
    get { id != 0 }
    set {
      if newValue, id == 0 {
        IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleSystemSleep as CFString,
                                    IOPMAssertionLevel(kIOPMAssertionLevelOn), reason as CFString, &id)
      } else if !newValue, id != 0 {
        IOPMAssertionRelease(id)
        id = 0
      }
    }
  }
}
