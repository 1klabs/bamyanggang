import Darwin
import Foundation
import SystemConfiguration

/// A local interface address the comma could reach us on.
public struct LocalAddress: Hashable, Sendable, Identifiable {
  public var interface: String
  /// What System Settings calls it: "Wi-Fi", "Thunderbolt Bridge", or the USB device's name
  /// for a USB link such as the comma's USB network.
  public var displayName: String
  public var address: String
  public var id: String { "\(interface)/\(address)" }
}

public enum NetworkInfo {
  /// IPv4 addresses of up, non-loopback interfaces (Wi-Fi, Ethernet, USB/Thunderbolt NICs).
  public static func localIPv4() -> [LocalAddress] {
    var head: UnsafeMutablePointer<ifaddrs>?
    guard getifaddrs(&head) == 0, let first = head else { return [] }
    defer { freeifaddrs(head) }

    let names = displayNames()
    var result: [LocalAddress] = []
    for ptr in sequence(first: first, next: { $0.pointee.ifa_next }) {
      let ifa = ptr.pointee
      let flags = Int32(ifa.ifa_flags)
      guard let addr = ifa.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET),
            flags & IFF_UP != 0, flags & IFF_LOOPBACK == 0 else { continue }
      var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
      guard getnameinfo(addr, socklen_t(addr.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 else {
        continue
      }
      let name = String(cString: ifa.ifa_name)
      guard !name.hasPrefix("utun"), !name.hasPrefix("bridge") else { continue }
      result.append(LocalAddress(interface: name, displayName: names[name] ?? name,
                                 address: String(decoding: host.prefix { $0 != 0 }.map(UInt8.init), as: UTF8.self)))
    }
    return result.sorted { $0.interface < $1.interface }
  }

  /// BSD name -> localized display name, from SystemConfiguration.
  private static func displayNames() -> [String: String] {
    guard let all = SCNetworkInterfaceCopyAll() as? [SCNetworkInterface] else { return [:] }
    var names: [String: String] = [:]
    for iface in all {
      if let bsd = SCNetworkInterfaceGetBSDName(iface) as String?,
         let name = SCNetworkInterfaceGetLocalizedDisplayName(iface) as String? {
        names[bsd] = name
      }
    }
    return names
  }
}
