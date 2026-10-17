@preconcurrency import CoreBluetooth
import BamyanggangProtocol

/// Publishes the server's status over Bluetooth LE for the iPhone app, so the phone can show it
/// with no network between them: one readable characteristic holding ServerStatus.compactEncoded().
@MainActor
final class BluetoothPublisher: NSObject {
  /// the latest status, served as is to every read
  var value = Data()
  private var manager: CBPeripheralManager?
  private let status = CBMutableCharacteristic(type: CBUUID(string: ServerStatus.bluetoothStatus), properties: [.read],
                                               value: nil, permissions: [.readable])

  func start() {
    if manager == nil { manager = CBPeripheralManager(delegate: self, queue: nil) }
  }
}

extension BluetoothPublisher: CBPeripheralManagerDelegate {
  nonisolated func peripheralManagerDidUpdateState(_ peripheral: CBPeripheralManager) {
    MainActor.assumeIsolated {
      guard peripheral.state == .poweredOn else { return }
      let service = CBMutableService(type: CBUUID(string: ServerStatus.bluetoothService), primary: true)
      service.characteristics = [status]
      peripheral.removeAllServices()
      peripheral.add(service)
      peripheral.startAdvertising([CBAdvertisementDataServiceUUIDsKey: [service.uuid],
                                   CBAdvertisementDataLocalNameKey: "Bamyanggang"])
    }
  }

  nonisolated func peripheralManager(_ peripheral: CBPeripheralManager, didReceiveRead request: CBATTRequest) {
    MainActor.assumeIsolated {
      guard request.offset <= value.count else {
        peripheral.respond(to: request, withResult: .invalidOffset)
        return
      }
      request.value = Data(value.dropFirst(request.offset))  // long reads come in pieces
      peripheral.respond(to: request, withResult: .success)
    }
  }
}
