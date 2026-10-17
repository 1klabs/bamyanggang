@preconcurrency import CoreBluetooth
import BamyanggangProtocol
import Foundation

/// Reads the server's status from the Mac over Bluetooth LE (see the Mac app's BluetoothPublisher):
/// finds the nearest Bamyanggang, stays connected, and reads its status characteristic on demand.
@MainActor @Observable
final class BluetoothClient: NSObject {
  enum Failure: LocalizedError {
    case off, unauthorized, searching, timeout

    var errorDescription: String? {
      switch self {
      case .off: String(localized: "Bluetooth is off")
      case .unauthorized: String(localized: "Bluetooth access is off for this app in Settings")
      case .searching: String(localized: "Looking for Bamyanggang nearby…")
      case .timeout: String(localized: "The Mac didn't answer")
      }
    }
  }

  private(set) var peerName: String?
  @ObservationIgnored private var central: CBCentralManager?
  @ObservationIgnored private var peripheral: CBPeripheral?
  @ObservationIgnored private var characteristic: CBCharacteristic?
  @ObservationIgnored private var pending: (id: Int, continuation: CheckedContinuation<Data, Error>)?
  @ObservationIgnored private var reads = 0
  private let service = CBUUID(string: ServerStatus.bluetoothService)
  private let status = CBUUID(string: ServerStatus.bluetoothStatus)

  func readStatus() async throws -> Data {
    guard let central else {
      central = CBCentralManager(delegate: self, queue: nil)  // asks for Bluetooth access the first time
      throw Failure.searching
    }
    switch central.state {
    case .poweredOn: break
    case .unauthorized: throw Failure.unauthorized
    case .poweredOff: throw Failure.off
    default: throw Failure.searching
    }
    guard let peripheral, peripheral.state == .connected, let characteristic else {
      scan()
      throw Failure.searching
    }
    reads += 1
    let id = reads
    return try await withCheckedThrowingContinuation { continuation in
      pending = (id, continuation)
      peripheral.readValue(for: characteristic)
      Task { [weak self] in
        try? await Task.sleep(for: .seconds(2))
        self?.finish(id, .failure(Failure.timeout))
      }
    }
  }

  func disconnect() {
    central?.stopScan()
    if let peripheral { central?.cancelPeripheralConnection(peripheral) }
    reset()
  }

  private func scan() {
    guard let central, central.state == .poweredOn, !central.isScanning, peripheral == nil else { return }
    central.scanForPeripherals(withServices: [service])
  }

  private func reset() {
    peripheral = nil
    characteristic = nil
    peerName = nil
    if let pending { finish(pending.id, .failure(Failure.searching)) }
  }

  private func finish(_ id: Int, _ result: Result<Data, Error>) {
    guard let pending, pending.id == id else { return }
    self.pending = nil
    pending.continuation.resume(with: result)
  }
}

extension BluetoothClient: CBCentralManagerDelegate, CBPeripheralDelegate {
  nonisolated func centralManagerDidUpdateState(_ central: CBCentralManager) {
    MainActor.assumeIsolated {
      if central.state == .poweredOn { scan() } else { reset() }
    }
  }

  nonisolated func centralManager(_ central: CBCentralManager, didDiscover peripheral: CBPeripheral,
                                  advertisementData: [String: Any], rssi RSSI: NSNumber) {
    let name = advertisementData[CBAdvertisementDataLocalNameKey] as? String
    MainActor.assumeIsolated {
      guard self.peripheral == nil else { return }
      central.stopScan()
      self.peripheral = peripheral
      peerName = peripheral.name ?? name
      central.connect(peripheral)
    }
  }

  nonisolated func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
    MainActor.assumeIsolated {
      peripheral.delegate = self
      peripheral.discoverServices([service])
    }
  }

  nonisolated func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
    MainActor.assumeIsolated {
      reset()
      scan()
    }
  }

  nonisolated func centralManager(_ central: CBCentralManager, didDisconnectPeripheral peripheral: CBPeripheral,
                                  error: Error?) {
    MainActor.assumeIsolated {
      guard peripheral == self.peripheral else { return }
      reset()
      scan()
    }
  }

  nonisolated func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
    MainActor.assumeIsolated {
      guard let found = peripheral.services?.first(where: { $0.uuid == service }) else { return }
      peripheral.discoverCharacteristics([status], for: found)
    }
  }

  nonisolated func peripheral(_ peripheral: CBPeripheral, didDiscoverCharacteristicsFor service: CBService, error: Error?) {
    MainActor.assumeIsolated {
      characteristic = service.characteristics?.first { $0.uuid == status }
    }
  }

  nonisolated func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
    let value = characteristic.value
    MainActor.assumeIsolated {
      guard let pending else { return }
      if let error {
        finish(pending.id, .failure(error))
      } else {
        finish(pending.id, .success(value ?? Data()))
      }
    }
  }
}
